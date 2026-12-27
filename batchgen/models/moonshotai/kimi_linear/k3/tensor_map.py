# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-K3 / Kimi-K3.1 checkpoint <-> BatchGen tensor-name / shape map.

Owns the three declarations that must agree with the artifact or the model loads
and returns confidently wrong logits:

  1. ``state_dict_name_map`` — checkpoint name -> (module_key, tensor_key), for
     the four streamed module rings.
  2. ``module_shapes`` / ``weight_dtypes`` / ``tensor_dtypes`` — the GPU ring-slot
     geometry.
  3. the skeleton + explicit-ignore partition of everything else.

:func:`reconcile_k3_checkpoint` proves offline, from the shard headers, that the
three partition the checkpoint exactly and that the declared bytes equal
``metadata.total_size``.  It is wired into the parameter server as a mandatory
startup gate, not merely into a test: BatchGen has never exercised
``module_shapes`` for ``attn`` / ``kda_attn`` / ``shared_expert`` (those rings are
resident in every shipped model), so K3 is the first consumer of three quarters
of that surface.

Facts below were read out of the released checkpoint on ``<gpu-host>``
(``/path/to/models/Kimi-K3``):

  * 497,220 index entries, ``metadata.total_size`` 1,560,860,324,864 B, 60
    distinct name templates (29 module + 19 text skeleton + 12 vision).
  * every text tensor is prefixed ``language_model.``; Kimi-Linear-48B has no
    prefix.
  * ``self_attn.g_proj.weight`` appears on BOTH layer kinds (93x): the KDA
    full-rank gate and the MLA output gate.  One handler serves both.
  * ``self_attn.A_log`` ships **F32[128]** — a per-head [96] vector zero-padded up
    to 128 (ACTIVATION_FLOW.md D2).  Deriving its length from ``num_heads``
    under-declares the buffer.
  * ``self_attn.{q,k,v}_conv1d.weight`` and ``self_attn.o_norm.weight`` ship
    **F32** in K3 (they are BF16 in the 48B).  Same names, different checkpoint,
    different dtype — hence the explicit ``tensor_dtypes`` overrides.
  * routed experts ship ``w{1,2,3}.weight_packed`` + ``.weight_scale`` only.
    There is no ``.weight`` for any routed expert.

Kimi-K3.1-Pro (``model_type`` ``kimi_k31``) shares every declaration here and
adds exactly one thing: the five ``self_attn.indexer.*`` tensors on the 24
full-attention layers (:data:`K3_MLA_INDEXER_TENSOR_NAMES`).  Measured from the
two released ``model.safetensors.index.json`` files: 497,340 vs 497,220
tensors, 120 added and 0 removed or changed, ``metadata.total_size``
1,561,217,377,280 vs 1,560,860,324,864.  Everything else — the KDA layers, the
MoE, the MXFP4 packing, the skeleton and the vision tower — is
byte-identical, so the two identities share this map and are kept apart by
:data:`K3_MODEL_TYPES` plus the ``dsa_config`` gate in
:func:`validate_k3_config`.

With vision_config, the prefill-only tower and projector are required skeleton
tensors. Text-only configurations retain the historical ignore pins.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from batchgen.config.layer_truncation import unserved_layer_range
from batchgen.models.weight_reconciler import (
    IgnoreRule,
    ReconcileSpec,
    ReconcileReport,
    read_index,
    read_converted_ckpt_headers,
    read_safetensors_headers,
    reconcile,
)

from .mxfp4_layout import (
    routed_expert_module_shapes,
    routed_expert_tensor_dtypes,
    routed_expert_tensor_names,
    routed_expert_tp_module_shapes,
    routed_expert_tp_tensor_dtypes,
    validate_quantization_config,
)
from . import mxfp4_layout


# --------------------------------------------------------------------------- #
#  Checkpoint-level constants (verified against the released index/shards)      #
# --------------------------------------------------------------------------- #

#: Every K3 text tensor carries this prefix; Kimi-Linear-48B has none.
K3_CKPT_PREFIX = "language_model."

#: ``self_attn.A_log`` is a per-head [num_heads] vector zero-padded up to this
#: length.  MUST NOT be derived from the KDA head count (96): the checkpoint
#: ships F32[128] and a [96] declaration under-copies by 128 B per KDA layer.
K3_A_LOG_PADDED_LEN = 128

K3_MODULE_TYPES = ("attn", "kda_attn", "shared_expert", "routed_expert")

K3_VISION_TENSOR_COUNT = 168
K3_VISION_BYTES = 894_717_952

#: Legacy text-only configurations can still reference a full checkpoint.
K3_IGNORE_RULES = (
    IgnoreRule(prefix="vision_tower.", reason="No vision_config for MoonViT-V2."),
    IgnoreRule(prefix="mm_projector.", reason="No vision_config for PatchMergerV2."),
)

K3_VISION_PREFIXES = tuple(rule.prefix for rule in K3_IGNORE_RULES)
K3_IGNORED_TENSOR_COUNT = K3_VISION_TENSOR_COUNT
K3_IGNORED_BYTES = K3_VISION_BYTES

#: ``Parameter_Server.cpp:404-405`` rounds the per-file global offset up to 4 KiB.
_SHM_ALIGNMENT = 4096


# --------------------------------------------------------------------------- #
#  Module tensor keys                                                          #
#                                                                              #
#  CONTRACT: tensor_key == checkpoint suffix == model.py parameter name.       #
#  ``apply_weights`` (models/wrappers/base.py:163-178) silently skips any name  #
#  that is not a module parameter, so a rename on either side is a             #
#  silent-zeros bug.                                                           #
# --------------------------------------------------------------------------- #

#: Kimi-K3.1 ONLY: the sparse-attention indexer, on each of the 24
#: full-attention layers and nowhere else.  These five patterns are the
#: COMPLETE delta between the two released checkpoints: diffing the indexes
#: gives exactly 120 new tensors (5 x 24) and zero removed, and their bf16
#: bytes sum to 14,877,184 per layer — 24 x that is 357,052,416, which is
#: exactly ``metadata.total_size`` K3.1 (1,561,217,377,280) minus K3
#: (1,560,860,324,864).  BF16, never quantized: the MXFP4 quantization_config
#: ignores ``re:.*self_attn.*``, which covers the indexer subtree.
#:
#: Checkpoint layer indexes are 0-BASED (3, 7, ..., 91, 92) — the same 24
#: layers that carry ``q_a_proj``.  ``dsa_config['dsa_layers']`` lists them
#: 1-BASED (4, 8, ..., 92, 93), exactly like ``linear_attn_config``'s lists.
K3_MLA_INDEXER_TENSOR_NAMES: Tuple[str, ...] = (
    "indexer.wq_b.weight",
    "indexer.wk.weight",
    "indexer.weights_proj.weight",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
)

#: The eight keys of ``text_config.dsa_config``.  The checkpoint's own
#: ``configuration_kimi_k3.py`` stores the block unvalidated, so this list is
#: the loader-side gate; ``kimi_k3/config.py`` holds the model-side parse and
#: ``tests/test_kimi_k31_config.py`` proves the two agree.
K3_DSA_CONFIG_KEYS: Tuple[str, ...] = (
    "dsa_layers",
    "index_topk",
    "index_head_dim",
    "index_num_heads",
    "index_rope_dim",
    "index_k_norm_type",
    "index_topk_freq",
    "index_skip_topk_offset",
)

#: Wrapper ``model_type`` values this map serves, and whether that identity
#: carries the indexer.  K3 and K3.1 share every other declaration in this
#: file, so they share the map; the flag is what keeps them from sharing the
#: WRONG one.
K3_MODEL_TYPES: Dict[str, bool] = {
    "kimi_k3": False,
    "kimi_k31": True,
}

#: NoPE-MLA, 24 layers.  Deltas vs the 48B: Q is factored through a LoRA triple
#: instead of a single ``q_proj``, and there is a sigmoid output gate ``g_proj``.
K3_MLA_TENSOR_NAMES: Tuple[str, ...] = (
    "q_a_proj.weight",
    "q_a_layernorm.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "kv_b_proj.weight",
    "o_proj.weight",
    "g_proj.weight",
)

#: KDA linear attention, 69 layers.  Delta vs the 48B: the gate is a single
#: FULL-RANK ``g_proj`` instead of the ``g_a_proj``/``g_b_proj`` low-rank pair.
K3_KDA_TENSOR_NAMES: Tuple[str, ...] = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "A_log",
    "f_a_proj.weight",
    "f_b_proj.weight",
    "dt_bias",
    "b_proj.weight",
    "g_proj.weight",
    "o_norm.weight",
    "o_proj.weight",
)

#: One shared-expert MLP per MoE layer (``n_shared_experts`` is a width
#: multiplier on ONE module, not a module count).  Identical to the 48B.
K3_SHARED_EXPERT_TENSOR_NAMES: Tuple[str, ...] = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


# --------------------------------------------------------------------------- #
#  Skeleton templates (resident; NOT in the name map)                          #
#                                                                              #
#  Every checkpoint tensor absent from the name map is promoted to             #
#  ``skeleton_state_dict_`` by the C++ parameter server without a word          #
#  (Parameter_Server.cpp:357-397).  Listing them explicitly is what lets the    #
#  reconciler prove the partition is total instead of trusting that default.    #
#  Names are model.py parameter names; the checkpoint name is the same string   #
#  prefixed with ``language_model.``.                                          #
# --------------------------------------------------------------------------- #

_SKELETON_GLOBAL = (
    ("model.embed_tokens.weight", "vocab_hidden", torch.bfloat16),
    ("lm_head.weight", "vocab_hidden", torch.bfloat16),
    ("model.norm.weight", "hidden", torch.bfloat16),
    # Block Attention Residual final stage (model level, after all layers).
    ("model.output_attn_res_norm.weight", "hidden", torch.bfloat16),
    ("model.output_attn_res_proj.weight", "one_hidden", torch.bfloat16),
)

#: On every layer.  ``*_res_*`` are the Block Attention Residual depth-mixer
#: parameters — no 48B analogue.
_SKELETON_PER_LAYER = (
    ("input_layernorm.weight", "hidden", torch.bfloat16),
    ("post_attention_layernorm.weight", "hidden", torch.bfloat16),
    ("self_attention_res_norm.weight", "hidden", torch.bfloat16),
    ("self_attention_res_proj.weight", "one_hidden", torch.bfloat16),
    ("mlp_res_norm.weight", "hidden", torch.bfloat16),
    ("mlp_res_proj.weight", "one_hidden", torch.bfloat16),
)

#: On MoE layers only.  The LatentMoE projections sit on the TOKEN stream (once
#: per token, outside dispatch) and are 51.4 MB each — resident by design.
_SKELETON_PER_MOE_LAYER = (
    ("block_sparse_moe.gate.weight", "experts_hidden", torch.bfloat16),
    ("block_sparse_moe.gate.e_score_correction_bias", "experts", torch.float32),
    ("block_sparse_moe.routed_expert_down_proj.weight", "latent_hidden", torch.bfloat16),
    ("block_sparse_moe.routed_expert_up_proj.weight", "hidden_latent", torch.bfloat16),
    ("block_sparse_moe.routed_expert_norm.weight", "latent", torch.bfloat16),
)

#: Layer 0 only (``first_k_dense_replace == 1``): a KDA layer with a dense MLP
#: and no ``block_sparse_moe`` subtree at all.
_SKELETON_DENSE_MLP = (
    ("mlp.gate_proj.weight", "ffn_hidden", torch.bfloat16),
    ("mlp.up_proj.weight", "ffn_hidden", torch.bfloat16),
    ("mlp.down_proj.weight", "hidden_ffn", torch.bfloat16),
)


# --------------------------------------------------------------------------- #
#  Dims + config validation                                                    #
# --------------------------------------------------------------------------- #

def _k3_dims(cfg) -> Dict[str, int]:
    lac = getattr(cfg, "linear_attn_config", None) or {}
    dims = {
        "hidden": int(cfg.hidden_size),
        "vocab": int(cfg.vocab_size),
        "ffn": int(cfg.intermediate_size),
        "latent": int(cfg.routed_expert_hidden_size),
        "moe_ffn": int(cfg.moe_intermediate_size),
        "experts": int(cfg.n_routed_experts),
        "kv_lora": int(cfg.kv_lora_rank),
        "q_lora": int(cfg.q_lora_rank),
        "nope": int(cfg.qk_nope_head_dim),
        "rope": int(cfg.qk_rope_head_dim),
        "v_head": int(cfg.v_head_dim),
        "heads": int(cfg.num_attention_heads),
        "kda_heads": int(lac["num_heads"]),
        "kda_head_dim": int(lac["head_dim"]),
        "conv_w": int(lac.get("short_conv_kernel_size", 4)),
    }
    dims["q_head"] = dims["nope"] + dims["rope"]                    # 192
    dims["kda_proj"] = dims["kda_heads"] * dims["kda_head_dim"]     # 12288
    dims["compressed_kv"] = dims["kv_lora"] + dims["rope"]          # 576
    dims["shared_ffn"] = int(cfg.n_shared_experts) * dims["moe_ffn"]  # 6144
    return dims


def k3_routed_expert_tp_slot(cfg, tp_size: int) -> Tuple[
    Dict[str, List[int]], Dict[str, torch.dtype], int,
]:
    """The routed-expert ring slot of a tensor-parallel streamed prefill.

    Returns ``(module_shapes, tensor_dtypes, slots_per_layer)``: per expert,
    this rank's ``1/tp_size`` slice as the four fused-kernel operands, and one
    slot per checkpoint expert, because every rank streams its slice of every
    expert. Read from the same dims as :func:`k3_module_shapes`, so the TP slot
    and the checkpoint expert cannot disagree on F or the latent width.
    """
    dims = _k3_dims(cfg)
    return (
        routed_expert_tp_module_shapes(dims["moe_ffn"], dims["latent"], tp_size),
        routed_expert_tp_tensor_dtypes(),
        dims["experts"],
    )


def k3_dsa_block(cfg) -> Optional[Dict[str, Any]]:
    """The raw ``dsa_config`` dict of a K3.1 config, or ``None`` for dense K3.

    Read through ``getattr`` so a config class that predates the field (and the
    offline stand-ins in the test suite) is dense rather than a crash.
    """
    raw = getattr(cfg, "dsa_config", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(
            "dsa_config must be the raw config.json object (a dict), got "
            "{}".format(type(raw).__name__))
    return raw


def k3_indexer_dims(cfg) -> Optional[Dict[str, int]]:
    """``{heads, head_dim, index_dim, topk}`` of the indexer, or ``None``.

    Called only after :func:`validate_k3_config`, which proves the keys exist
    and the geometry is positive.
    """
    dsa = k3_dsa_block(cfg)
    if dsa is None:
        return None
    heads = int(dsa["index_num_heads"])
    head_dim = int(dsa["index_head_dim"])
    return {
        "heads": heads,
        "head_dim": head_dim,
        "index_dim": heads * head_dim,
        "topk": int(dsa["index_topk"]),
    }


def _dsa_config_problems(cfg, model_type, lac) -> List[str]:
    """Loader-side gate on ``dsa_config``; mirrors ``kimi_k3/config.py``.

    Deliberately a second, independent statement of the same invariants: this
    module is the one the parameter server runs at startup, and it must not
    depend on the model package (it is loaded by file path in the offline
    suite).  ``tests/test_kimi_k31_config.py`` holds both sides to the same
    verdict on the released configs and on each mutation.
    """
    problems: List[str] = []
    dsa = k3_dsa_block(cfg)
    expects_dsa = K3_MODEL_TYPES.get(model_type, False)

    if dsa is None:
        if expects_dsa:
            problems.append(
                "model_type is {!r} but dsa_config is absent. The indexer is "
                "the only delta vs Kimi-K3: without it the checkpoint's 120 "
                "indexer tensors have no destination in the name map and the "
                "24 full-attention layers would silently run dense."
                .format(model_type))
        return problems

    if not expects_dsa:
        problems.append(
            "dsa_config is set but model_type is {!r}; the released Kimi-K3 "
            "checkpoint ships no self_attn.indexer.* tensors, so declaring "
            "them would over-size the attn ring slot and leave the indexer "
            "weights uninitialised.".format(model_type))

    unknown = sorted(k for k in dsa if k not in K3_DSA_CONFIG_KEYS)
    if unknown:
        problems.append(
            "dsa_config carries unknown key(s) {}; known keys are {}. Unknown "
            "keys are never silently dropped.".format(
                unknown, list(K3_DSA_CONFIG_KEYS)))
    missing = [k for k in K3_DSA_CONFIG_KEYS if dsa.get(k) is None]
    # index_rope_dim is legitimately 0, which `.get(k) is None` passes but a
    # truthiness test would not; it is checked for PRESENCE only.
    if "index_rope_dim" in missing and "index_rope_dim" in dsa:
        missing.remove("index_rope_dim")
    if missing:
        problems.append(
            "dsa_config is missing required key(s) {}. Every indexer dimension "
            "is load-bearing for the name map and the ring slot; none is "
            "defaulted.".format(sorted(missing)))
    if missing or unknown:
        return problems

    for key in ("index_topk", "index_head_dim", "index_num_heads"):
        if int(dsa[key]) <= 0:
            problems.append("dsa_config['{}'] must be positive".format(key))
    if int(dsa["index_rope_dim"]) != 0:
        problems.append(
            "dsa_config['index_rope_dim'] is {}; only the NoPE index path is "
            "implemented (K3.1 ships 0)".format(dsa["index_rope_dim"]))
    if str(dsa["index_k_norm_type"]) != "layernorm":
        problems.append(
            "dsa_config['index_k_norm_type'] is {!r}; only 'layernorm' is "
            "implemented, and it is what makes indexer.k_norm.bias a declared "
            "tensor".format(dsa["index_k_norm_type"]))
    if int(dsa["index_topk_freq"]) != 1:
        problems.append(
            "dsa_config['index_topk_freq'] is {}; only 1 (every DSA layer owns "
            "its top-k) is implemented. The checkpoint confirms 1: all 24 "
            "full-attention layers ship indexer weights, so no layer has a "
            "previous layer's selection to reuse.".format(dsa["index_topk_freq"]))

    dsa_layers = set(int(x) for x in (dsa.get("dsa_layers") or []))
    full_attn = set(int(x) for x in ((lac or {}).get("full_attn_layers") or []))
    if not dsa_layers:
        problems.append("dsa_config['dsa_layers'] is empty")
    elif full_attn and dsa_layers != full_attn:
        problems.append(
            "dsa_config['dsa_layers'] != linear_attn_config['full_attn_layers'] "
            "(only={}, missing={}). The declarations below put the indexer "
            "tensors in the `attn` ring slot, which every full-attention layer "
            "shares, so the two sets must coincide exactly or the slot is "
            "wrong for some layer. Both lists are 1-INDEXED.".format(
                sorted(dsa_layers - full_attn)[:8],
                sorted(full_attn - dsa_layers)[:8]))
    return problems


def validate_k3_config(cfg) -> None:
    """Hard-fail on every K3 feature switch that can be silently dropped.

    ``KimiLinearConfig.from_hf_dict`` filters unknown keys (config.py:150-151)
    and every K3-only switch defaults to ``None``/``False``, so a key-name miss
    produces a model that loads, runs, and is wrong.  Every problem is collected
    and reported at once, because fixing them one raise at a time is how a
    config lands half-right.

    If the released ``config.json`` spells one of these keys differently, add the
    alias to ``_HF_ALIASES`` in ``config.py``.  Do NOT delete the check.
    """
    problems: List[str] = []

    model_type = getattr(cfg, "model_type", None)
    if model_type not in K3_MODEL_TYPES:
        problems.append(
            "model_type is {!r}, expected one of {}. The name-pattern registry "
            "shortcut (model_registry.py:232-238) returns "
            "CONFIG_REGISTRY['kimi_k3']() == KimiLinearConfig() with its 48B "
            "DEFAULTS, whose model_type field is the literal 'kimi_linear'. "
            "Build the config with KimiLinearConfig.from_json(<cache_dir>/"
            "config.json), which flattens text_config and stamps the wrapper's "
            "own model_type."
            .format(model_type, sorted(K3_MODEL_TYPES))
        )

    lac = getattr(cfg, "linear_attn_config", None) or {}
    if not lac:
        problems.append(
            "linear_attn_config is absent — is_kda_layer() would return False "
            "for every layer and all layers would silently become MLA "
            "(config.py:172-175)."
        )
    else:
        kda_layers = lac.get("kda_layers")
        full_attn = lac.get("full_attn_layers")
        n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
        if not kda_layers:
            problems.append(
                "linear_attn_config['kda_layers'] is missing or empty. "
                "is_kda_layer() reads ONLY this key (config.py:172-175), so "
                "every layer would be treated as MLA and the KDA weights would "
                "have no destination. If the checkpoint declares the split as "
                "'full_attn_layers' only, derive kda_layers from it in "
                "config.py — explicitly, 1-indexed — rather than defaulting."
            )
        elif full_attn:
            expected = set(range(1, n_layers + 1))
            union = set(int(x) for x in kda_layers) | set(int(x) for x in full_attn)
            overlap = set(int(x) for x in kda_layers) & set(int(x) for x in full_attn)
            if overlap or union != expected:
                problems.append(
                    "linear_attn_config layer lists do not partition "
                    "1..{} (1-INDEXED, configuration_kimi_k3.py layer lists). "
                    "overlap={}, missing={}, extra={}. A 0-indexed read offsets "
                    "every attention layer by one and loads MLA weights into "
                    "KDA modules.".format(
                        n_layers, sorted(overlap)[:8],
                        sorted(expected - union)[:8], sorted(union - expected)[:8],
                    )
                )
        if not lac.get("use_full_rank_gate", False):
            problems.append(
                "linear_attn_config['use_full_rank_gate'] is not True, but the "
                "checkpoint ships a single full-rank self_attn.g_proj on every "
                "layer and no g_a_proj/g_b_proj anywhere."
            )

    if getattr(cfg, "q_lora_rank", None) is None:
        problems.append(
            "q_lora_rank is None — K3 MLA factors Q through "
            "q_a_proj/q_a_layernorm/q_b_proj (1536). A direct q_proj has no "
            "checkpoint tensor to load from."
        )
    if not getattr(cfg, "mla_use_output_gate", False):
        problems.append(
            "mla_use_output_gate is False, but the checkpoint ships "
            "self_attn.g_proj on every MLA layer."
        )
    if getattr(cfg, "routed_expert_hidden_size", None) is None:
        problems.append(
            "routed_expert_hidden_size is None — LatentMoE would be off and "
            "experts would run in hidden space (K=7168), but the checkpoint's "
            "expert K is 3584/3072."
        )
    if not getattr(cfg, "latent_moe_use_norm", False):
        problems.append(
            "latent_moe_use_norm is False, but the checkpoint ships "
            "block_sparse_moe.routed_expert_norm on every MoE layer."
        )
    if getattr(cfg, "attn_res_block_size", None) is None:
        problems.append(
            "attn_res_block_size is None — Block Attention Residuals would be "
            "off, but the checkpoint ships self_attention_res_* / mlp_res_* on "
            "every layer and output_attn_res_* at model level."
        )
    if getattr(cfg, "hidden_act", None) != "situ":
        problems.append(
            "hidden_act is {!r}, expected 'situ'.".format(
                getattr(cfg, "hidden_act", None))
        )
    if getattr(cfg, "activation_situ_beta", None) is None or \
            getattr(cfg, "activation_situ_linear_beta", None) is None:
        problems.append(
            "activation_situ_beta / activation_situ_linear_beta are absent — "
            "model.py falls back to SiLU via `beta or 1.0`, which also fires on "
            "a legitimate 0.0."
        )
    if int(getattr(cfg, "num_nextn_predict_layers", 0) or 0) != 0:
        problems.append(
            "num_nextn_predict_layers != 0 — MTP heads are unimplemented for "
            "K3 and the released checkpoint ships 0."
        )
    if int(getattr(cfg, "first_k_dense_replace", 0) or 0) < 1:
        problems.append(
            "first_k_dense_replace < 1, but the checkpoint ships "
            "layers.0.mlp.{gate,up,down}_proj — layer 0 is dense."
        )

    problems.extend(_dsa_config_problems(cfg, model_type, lac))

    try:
        validate_quantization_config(
            getattr(cfg, "quantization_config", None), model_type)
    except Exception as exc:                       # noqa: BLE001 — re-reported below
        problems.append(str(exc))

    if problems:
        raise ValueError(
            "Kimi-K3 config is not loadable — {} problem(s):\n  - {}".format(
                len(problems), "\n  - ".join(problems))
        )

    if not cfg.is_kda_layer(0):
        raise ValueError(
            "Layer 0 must be KDA — the checkpoint ships layers.0.self_attn."
            "A_log and layers.0.self_attn.q_conv1d (and a dense layers.0.mlp)."
        )


# --------------------------------------------------------------------------- #
#  1. state_dict_name_map + weight_copy_task                                    #
# --------------------------------------------------------------------------- #

def build_k3_state_dict_name_map(cfg) -> Tuple[Dict[str, Dict[str, str]],
                                               Dict[str, List[str]]]:
    """Return ``(state_dict_name_map, weight_copy_task)`` for Kimi-K3.

    ``weight_copy_task`` lists module keys in layer-major ascending order — the
    order the forwards MUST consume them in, or the single-threaded producer
    stalls and ``get_weights`` throws its stall error.  The queue the worker actually
    installs comes from the PSM's ``configure_prefill()``; this is the reference
    ordering that must reproduce.
    """
    validate_k3_config(cfg)
    prefix = K3_CKPT_PREFIX
    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(cfg.n_routed_experts)
    first_moe = int(cfg.first_k_dense_replace)
    expert_names = routed_expert_tensor_names()

    dsa = k3_dsa_block(cfg)
    mla_names = K3_MLA_TENSOR_NAMES
    if dsa is not None:
        # validate_k3_config proved dsa_layers == full_attn_layers, so every
        # MLA layer carries the indexer and one name list covers them all.
        mla_names = mla_names + K3_MLA_INDEXER_TENSOR_NAMES

    name_map: Dict[str, Dict[str, str]] = {}
    task: Dict[str, List[str]] = {t: [] for t in K3_MODULE_TYPES}

    for layer in range(n_layers):
        # --- attention: one g_proj handler serves BOTH layer kinds ---
        if cfg.is_kda_layer(layer):
            module_key = "kda_attn_{}".format(layer)
            names, ring = K3_KDA_TENSOR_NAMES, "kda_attn"
        else:
            module_key = "attn_{}".format(layer)
            names, ring = mla_names, "attn"
        for name in names:
            full = "{}model.layers.{}.self_attn.{}".format(prefix, layer, name)
            name_map[full] = {"module_key": module_key, "tensor_key": name}
        task[ring].append(module_key)

        # --- MoE (layer 0 is dense: no block_sparse_moe subtree at all) ---
        if layer < first_moe:
            continue

        for name in K3_SHARED_EXPERT_TENSOR_NAMES:
            full = "{}model.layers.{}.block_sparse_moe.shared_experts.{}".format(
                prefix, layer, name)
            name_map[full] = {
                "module_key": "shared_expert_{}".format(layer),
                "tensor_key": name,
            }
        task["shared_expert"].append("shared_expert_{}".format(layer))

        for expert in range(n_experts):
            module_key = "routed_expert_{}_{}".format(layer, expert)
            base = "{}model.layers.{}.block_sparse_moe.experts.{}.".format(
                prefix, layer, expert)
            for name in expert_names:
                name_map[base + name] = {
                    "module_key": module_key, "tensor_key": name,
                }
            task["routed_expert"].append(module_key)

    return name_map, task


def k3_vision_skeleton_declaration(cfg) -> Dict[str, Tuple[List[int], torch.dtype]]:
    """Derive the raw checkpoint keys and geometry without allocating weights."""
    vision = getattr(cfg, "vision_config", None)
    if vision is None:
        return {}
    from .vision import KimiK3VisionTower

    weights = KimiK3VisionTower(vision, device="meta").state_dict()
    total = sum(tensor.nbytes for tensor in weights.values())
    if len(weights) != K3_VISION_TENSOR_COUNT or total != K3_VISION_BYTES:
        raise ValueError(f"Unexpected Kimi-K3 vision layout: {len(weights)} tensors, {total} bytes")
    return {name: (list(tensor.shape), tensor.dtype) for name, tensor in weights.items()}


def k3_skeleton_declaration(cfg) -> Dict[str, Tuple[List[int], torch.dtype]]:
    """Explicit skeleton allowlist: ckpt name -> (shape, dtype).

    The C++ parameter server keys ``skeleton_state_dict_`` by the CHECKPOINT
    name. Only text entries carry the ``language_model.`` prefix, translated
    by :func:`k3_skeleton_key`. Vision names stay at the checkpoint root.
    """
    dims = _k3_dims(cfg)
    shape_of = {
        "hidden": [dims["hidden"]],
        "one_hidden": [1, dims["hidden"]],
        "vocab_hidden": [dims["vocab"], dims["hidden"]],
        "latent": [dims["latent"]],
        "experts": [dims["experts"]],
        "experts_hidden": [dims["experts"], dims["hidden"]],
        "latent_hidden": [dims["latent"], dims["hidden"]],
        "hidden_latent": [dims["hidden"], dims["latent"]],
        "ffn_hidden": [dims["ffn"], dims["hidden"]],
        "hidden_ffn": [dims["hidden"], dims["ffn"]],
    }
    out = k3_vision_skeleton_declaration(cfg)

    def add(param_name: str, shape_key: str, dtype: torch.dtype) -> None:
        out[K3_CKPT_PREFIX + param_name] = (shape_of[shape_key], dtype)

    for param_name, shape_key, dtype in _SKELETON_GLOBAL:
        add(param_name, shape_key, dtype)
    for layer in range(int(cfg.num_hidden_layers)):
        for suffix, shape_key, dtype in _SKELETON_PER_LAYER:
            add("model.layers.{}.{}".format(layer, suffix), shape_key, dtype)
        if layer < int(cfg.first_k_dense_replace):
            for suffix, shape_key, dtype in _SKELETON_DENSE_MLP:
                add("model.layers.{}.{}".format(layer, suffix), shape_key, dtype)
        else:
            for suffix, shape_key, dtype in _SKELETON_PER_MOE_LAYER:
                add("model.layers.{}.{}".format(layer, suffix), shape_key, dtype)
    return out


def k3_skeleton_key(model_param_name: str) -> str:
    """``model.layers.3.mlp_res_norm.weight`` -> the K3 checkpoint name."""
    return K3_CKPT_PREFIX + model_param_name


# --------------------------------------------------------------------------- #
#  2. module_shapes / dtypes                                                    #
# --------------------------------------------------------------------------- #

def k3_module_shapes(cfg) -> Tuple[
    Dict[str, Dict[str, List[int]]],
    Dict[str, torch.dtype],
    Dict[str, Dict[str, torch.dtype]],
]:
    """Return ``(module_shapes, weight_dtypes, tensor_dtypes)`` for K3.

    Cross-checked byte-for-byte against the released index by
    :func:`reconcile_k3_checkpoint`.  A wrong entry does NOT fail on GPU:
    ``blocking_copy_`` (HtoD_Engine.cu:232-238) copies the source byte size into the
    destination with no bound check, so an under-declared buffer overruns into
    the neighbouring tensor of the same slot and an over-declared one keeps a
    stale tail.
    """
    dims = _k3_dims(cfg)
    hidden = dims["hidden"]

    module_shapes: Dict[str, Dict[str, List[int]]] = {
        # NoPE-MLA, 464,392,192 B/layer
        "attn": {
            "q_a_proj.weight": [dims["q_lora"], hidden],                  # [1536, 7168]
            "q_a_layernorm.weight": [dims["q_lora"]],                     # [1536]  eps 1e-6
            "q_b_proj.weight": [dims["heads"] * dims["q_head"],
                                dims["q_lora"]],                          # [18432, 1536]
            "kv_a_proj_with_mqa.weight": [dims["compressed_kv"], hidden],  # [576, 7168]
            "kv_a_layernorm.weight": [dims["kv_lora"]],                   # [512]   eps 1e-6
            "kv_b_proj.weight": [dims["heads"] * (dims["nope"] + dims["v_head"]),
                                 dims["kv_lora"]],                        # [24576, 512]
            "o_proj.weight": [hidden, dims["heads"] * dims["v_head"]],    # [7168, 12288]
            "g_proj.weight": [dims["heads"] * dims["v_head"], hidden],    # [12288, 7168]
        },
        # KDA, 887,160,832 B BF16 + 640,000 B F32 per layer
        "kda_attn": {
            "q_proj.weight": [dims["kda_proj"], hidden],                  # [12288, 7168]
            "k_proj.weight": [dims["kda_proj"], hidden],
            "v_proj.weight": [dims["kda_proj"], hidden],
            "q_conv1d.weight": [dims["kda_proj"], 1, dims["conv_w"]],     # F32 [12288,1,4]
            "k_conv1d.weight": [dims["kda_proj"], 1, dims["conv_w"]],
            "v_conv1d.weight": [dims["kda_proj"], 1, dims["conv_w"]],
            "A_log": [K3_A_LOG_PADDED_LEN],                               # F32 [128]
            "f_a_proj.weight": [dims["kda_head_dim"], hidden],            # [128, 7168]
            "f_b_proj.weight": [dims["kda_proj"], dims["kda_head_dim"]],  # [12288, 128]
            "dt_bias": [dims["kda_proj"]],                                # F32 [12288]
            "b_proj.weight": [dims["kda_heads"], hidden],                 # [96, 7168]
            "g_proj.weight": [dims["kda_proj"], hidden],                  # [12288, 7168]
            "o_norm.weight": [dims["kda_head_dim"]],                      # F32 [128]
            "o_proj.weight": [hidden, dims["kda_proj"]],                  # [7168, 12288]
        },
        # shared expert, 264,241,152 B/layer
        "shared_expert": {
            "gate_proj.weight": [dims["shared_ffn"], hidden],             # [6144, 7168]
            "up_proj.weight": [dims["shared_ffn"], hidden],               # [6144, 7168]
            "down_proj.weight": [hidden, dims["shared_ffn"]],             # [7168, 6144]
        },
        # MXFP4 routed expert, 17,547,264 B each
        "routed_expert": routed_expert_module_shapes(
            dims["moe_ffn"], dims["latent"]),
    }

    # K3.1: the indexer joins the `attn` ring slot. 14,877,184 B/layer on top
    # of the 464,392,192 B dense MLA slot. BF16 like the rest of the slot, so
    # no `tensor_dtypes` override is needed (and adding one would be wrong:
    # the MXFP4 config ignores `re:.*self_attn.*`).
    indexer = k3_indexer_dims(cfg)
    if indexer is not None:
        module_shapes["attn"].update({
            "indexer.wq_b.weight": [indexer["index_dim"], dims["q_lora"]],  # [4096, 1536]
            "indexer.wk.weight": [indexer["head_dim"], hidden],             # [128, 7168]
            "indexer.weights_proj.weight": [indexer["heads"], hidden],      # [32, 7168]
            "indexer.k_norm.weight": [indexer["head_dim"]],                 # [128]
            "indexer.k_norm.bias": [indexer["head_dim"]],                   # [128]
        })

    weight_dtypes: Dict[str, torch.dtype] = {
        "attn": torch.bfloat16,
        "kda_attn": torch.bfloat16,
        "shared_expert": torch.bfloat16,
        # Routed experts stream PACKED; dequant happens inside the GEMM.
        "routed_expert": torch.uint8,
    }

    # Per-tensor overrides. NOT cosmetic: the slot is sized from these, and K3's
    # conv1d/A_log/dt_bias/o_norm are F32 where the 48B's are BF16 — a BF16
    # declaration is a 2x overrun per conv tensor (196,608 B into 98,304 B).
    tensor_dtypes: Dict[str, Dict[str, torch.dtype]] = {
        "kda_attn": {
            "q_conv1d.weight": torch.float32,
            "k_conv1d.weight": torch.float32,
            "v_conv1d.weight": torch.float32,
            "A_log": torch.float32,
            "dt_bias": torch.float32,
            "o_norm.weight": torch.float32,
        },
        "routed_expert": routed_expert_tensor_dtypes(),
    }
    return module_shapes, weight_dtypes, tensor_dtypes


# --------------------------------------------------------------------------- #
#  2b. Paged-KV geometry per token — computed, never a constant                 #
# --------------------------------------------------------------------------- #

def k3_mla_kv_bytes_per_token(cfg) -> int:
    """BF16 latent-KV bytes one token costs across ALL full-attention layers.

    ``compressed_kv_dim`` (kv_lora_rank + qk_rope_head_dim = 576) elements of
    BF16, one MQA head, times the number of MLA layers (24).  The KDA layers
    contribute nothing: their per-sequence conv/recurrent state is fixed-size
    and is not a function of context length.
    """
    dims = _k3_dims(cfg)
    n_mla = sum(1 for i in range(int(cfg.num_hidden_layers))
                if not cfg.is_kda_layer(i))
    return n_mla * dims["compressed_kv"] * 2


#: Per-token bytes of one page-split FP8 index key: ``index_head_dim`` e4m3
#: bytes plus ONE fp32 scale. DeepGEMM's ``fp8_paged_mqa_logits`` reads this
#: layout directly (per page: the keys, then the scales).
K31_INDEX_K_SCALE_BYTES = 4


def k31_index_k_bytes_per_token_per_layer(cfg) -> int:
    """One DSA layer's index-key bytes per token (132 for K3.1), or 0 for K3.

    Page-split FP8: ``index_head_dim`` (128) e4m3 bytes + one fp32 scale. The
    indexer caches ONE MQA key per token — not ``index_num_heads *
    index_head_dim``: the key is shared across the 32 index heads
    (``KimiK3Indexer.index_keys``).
    """
    indexer = k3_indexer_dims(cfg)
    if indexer is None:
        return 0
    return indexer["head_dim"] + K31_INDEX_K_SCALE_BYTES


def k31_indexer_kv_bytes_per_token(cfg) -> int:
    """Index-key bytes one token costs across all DSA layers, or 0 for K3."""
    dsa = k3_dsa_block(cfg)
    if dsa is None:
        return 0
    return len(dsa["dsa_layers"]) * k31_index_k_bytes_per_token_per_layer(cfg)


def k3_paged_kv_bytes_per_token(cfg) -> int:
    """Total paged-KV bytes per token: latent + (K3.1) index keys.

    K3   : 24 x 576 x 2                       = 27,648 B/token.
    K3.1 : 24 x (576 x 2 + 128 x 1 + 4)       = 30,816 B/token.

    The K3.1 index keys are page-split FP8 (the ReLU-gated DeepGEMM scorer's
    native layout), not bf16.

    This is the model-side declaration of the admission geometry.  Its
    consumer — the dual (primary + auxiliary) Host/GPU KV profile pair and the
    page-budget split that sizes them — lives in core
    (``batchgen/kv_cache/host_kv_mananger_config.py`` profile tables, consumed
    by ``batchgen_worker.py``); ``tests/unit/test_kimi_k31_kv_profile.py``
    holds the two to the same number.
    """
    return k3_mla_kv_bytes_per_token(cfg) + k31_indexer_kv_bytes_per_token(cfg)


# --------------------------------------------------------------------------- #
#  3. SHM reservation — computed, never a constant                             #
# --------------------------------------------------------------------------- #

def k3_shm_byte_size(cache_dir: str, converted_ckpt_dir: Optional[str] = None) -> int:
    """Shm reservation from converted sidecars, or the HF index before conversion.

    ``metadata.total_size`` is the exact sum of tensor bytes; the parameter
    server additionally 4 KiB-aligns each converted file's global offset
    (Parameter_Server.cpp:404-405), so add one alignment unit per shard.

    Released K3: 1,560,860,324,864 + 96*4096 = 1,560,860,718,080 B = 1453.66 GiB
    — 13.2x the 110 GiB constant the 48B path uses, which would SIGBUS mid-load.
    """
    if converted_ckpt_dir is not None and os.path.isdir(converted_ckpt_dir):
        index = read_converted_ckpt_headers(converted_ckpt_dir)
        return index.total_bytes + index.num_shards * _SHM_ALIGNMENT
    index_path = os.path.join(cache_dir or "", "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        raise FileNotFoundError(
            "{} not found. The K3 shm reservation is computed from the "
            "checkpoint index; there is no default byte size and there must not "
            "be one.".format(index_path)
        )
    index = read_index(index_path)
    return index.total_bytes + index.num_shards * _SHM_ALIGNMENT


# --------------------------------------------------------------------------- #
#  4. Offline reconciliation gate                                              #
# --------------------------------------------------------------------------- #

def k3_reconcile_spec(cfg,
                      ignored_count: Optional[int] = K3_IGNORED_TENSOR_COUNT,
                      ignored_bytes: Optional[int] = K3_IGNORED_BYTES
                      ) -> ReconcileSpec:
    """Package K3's declarations for :func:`weight_reconciler.reconcile`.

    With vision_config, every visual tensor is required and none are ignored.
    Text-only configs default to the released checkpoint's vision pins. The
    tower is independent of text depth, including for a truncated stage.
    A text-only stage without these weights must pass ``ignored_count=0,
    ignored_bytes=0`` explicitly (``reconcile_k3_checkpoint`` forwards both), so
    the change is visible in the call site rather than absorbed silently.
    ``ignored_bytes`` is used only in index mode; header mode measures it.
    """
    name_map, _ = build_k3_state_dict_name_map(cfg)
    module_shapes, weight_dtypes, tensor_dtypes = k3_module_shapes(cfg)
    has_vision = getattr(cfg, "vision_config", None) is not None
    return ReconcileSpec(
        name_map=name_map,
        module_shapes=module_shapes,
        weight_dtypes=weight_dtypes,
        tensor_dtypes=tensor_dtypes,
        skeleton=k3_skeleton_declaration(cfg),
        ignore_rules=() if has_vision else K3_IGNORE_RULES,
        ignored_count=0 if has_vision else ignored_count,
        ignored_bytes=0 if has_vision else ignored_bytes,
        unserved_layers=unserved_layer_range(cfg),
    )


def reconcile_k3_checkpoint(cache_dir: str, cfg, use_shard_headers: bool = True,
                            converted_ckpt_dir: Optional[str] = None,
                            **spec_kwargs: Any) -> ReconcileReport:
    """Prove the name map + skeleton + ignore list partition the checkpoint.

    ``use_shard_headers=True`` (DEFAULT) reads every shard's safetensors JSON
    header — a few hundred KB each, no weight byte — and compares shape AND
    dtype per tensor. Header and sidecar checks catch a BYTE-NEUTRAL shape
    error: declaring ``o_proj.weight`` as [12288, 7168] instead of [7168, 12288]
    passes the aggregate byte total, sizes the ``torch::zeros`` slot correctly
    (GPU_Weight_Buffer.cpp:121-122), copies without complaint, and hands the
    GEMM a transposed weight.  Measured on the released checkpoint: 6.1 s.

    ``use_shard_headers=False`` reads only ``model.safetensors.index.json`` —
    names plus ``metadata.total_size``.  It catches every name-level defect and
    any error in the declared byte TOTAL, and needs no shards, but it is blind
    to a transpose.  Use it only where the shards are genuinely unavailable, and
    never as the production gate.

    A supplied converted directory is the actual load source, so its sidecars
    take precedence even if raw HF shards remain mounted. Marlin's stored
    geometry differs from the raw-byte ring views but preserves their byte
    sizes. Only this disk comparison uses the repacked shapes; the ring-slot
    declarations stay unchanged.
    """
    spec = k3_reconcile_spec(cfg, **spec_kwargs)
    if converted_ckpt_dir is not None and os.path.isdir(converted_ckpt_dir):
        checkpoint = read_converted_ckpt_headers(converted_ckpt_dir)
        stored_layout = mxfp4_layout.read_expert_layout_sidecar(converted_ckpt_dir)
        if stored_layout == "native":
            for name, entry in spec.name_map.items():
                if not entry["module_key"].startswith("routed_expert_"):
                    continue
                actual = checkpoint.tensors.get(name)
                key = entry["tensor_key"]
                if actual is not None and key.endswith(".weight_packed") and actual.dtype != torch.uint8:
                    raise ValueError(
                        f"{converted_ckpt_dir}: {name} has dtype {actual.dtype}, "
                        "but expert_weight_layout.sidecar declares layout='native' "
                        "(raw uint8 MXFP4 weights required)."
                    )
            shapes = spec.module_shapes["routed_expert"]
            n_out, half_k = shapes["w2.weight_packed"]
            k = half_k * 2
            shapes["w2.weight_packed"] = [half_k, n_out]
            shapes["w2.weight_scale"] = [k // 32, n_out]
        elif mxfp4_layout.K3_ROUTED_EXPERTS_MARLIN:
            for name, entry in spec.name_map.items():
                if not entry["module_key"].startswith("routed_expert_"):
                    continue
                actual = checkpoint.tensors.get(name)
                key = entry["tensor_key"]
                if actual is not None and key.endswith(".weight_packed") and actual.dtype == torch.uint8:
                    raise ValueError(
                        f"{converted_ckpt_dir}: {name} contains raw uint8 routed-expert weights, "
                        "but K3_ROUTED_EXPERTS_MARLIN=True requires Marlin int32 weights. "
                        "Reconvert the HF checkpoint with Marlin repacking and pass "
                        "--converted-ckpt-dir pointing to converted_ckpt_marlin."
                    )
            shapes = spec.module_shapes["routed_expert"]
            dtypes = spec.tensor_dtypes["routed_expert"]
            for projection in ("w1", "w2", "w3"):
                packed, scale = projection + ".weight_packed", projection + ".weight_scale"
                n, half_k = shapes[packed]
                k = half_k * 2
                shapes[packed], shapes[scale] = [k // 16, n * 2], [k // 32, n]
                dtypes[packed], dtypes[scale] = torch.int32, torch.uint8
    elif use_shard_headers:
        checkpoint = read_safetensors_headers(cache_dir)
    else:
        index_path = os.path.join(cache_dir, "model.safetensors.index.json")
        if not os.path.isfile(index_path):
            raise FileNotFoundError(
                "{} not found — the K3 name map cannot be verified and must "
                "not be used unverified.".format(index_path)
            )
        checkpoint = read_index(index_path)
    return reconcile(checkpoint, spec)


def load_k3_config(cache_dir: str):
    """Build a validated K3 config from ``<cache_dir>/config.json``.

    The only supported way to get a K3 config: ``load_config(<hf id>)`` takes the
    name-pattern shortcut and returns ``KimiLinearConfig()`` with 48B DEFAULTS
    (model_registry.py:232-238), which is a loadable, runnable, wrong model.
    """
    cfg_json = os.path.join(cache_dir or "", "config.json")
    if not os.path.isfile(cfg_json):
        raise FileNotFoundError(
            "Kimi-K3 requires an on-disk config.json under --cache-dir (looked "
            "for {}). Every K3 feature switch is Optional/None in the built-in "
            "defaults and a miss on any one of them loads a wrong model."
            .format(cfg_json)
        )
    # Absolute, not relative: this module is also loaded by file path (offline
    # tests, tooling), where a `from ..config import` escapes the top-level
    # package and raises ImportError.
    from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig

    cfg = KimiLinearConfig.from_json(cfg_json)
    validate_k3_config(cfg)
    return cfg
