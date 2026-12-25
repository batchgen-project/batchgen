"""Serialized HY4 Flash inventory. Auxiliary weights belong to the full manifest only."""

import re
from collections import Counter

GROUP_EMBEDDING = "embedding"
GROUP_MLA = "mla_attention"
GROUP_INDEXER = "dsa_indexer"
GROUP_GATE_SINK = "attn_gate_sink"
GROUP_IHC = "hyper_connections"
GROUP_NORM = "layer_norms"
GROUP_DENSE_MLP = "dense_mlp"
GROUP_MOE = "moe"
GROUP_HEAD = "lm_head"
GROUP_DFLY = "dfly_drafter"      # loaded only with explicit load_dfly=True
GROUP_DRAFT = GROUP_DFLY
GROUP_VIT = "vision_tower"

_MLA_SUFFIXES = (
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
)
_GATE_SINK_SUFFIXES = (
    "self_attn.linear_gate.weight",
    "self_attn.learnable_sink_param",
)
_IHC_CARRIERS = ("hc_attn_layer", "hc_mlp_layer")
_IHC_PARAMS = ("hc_base", "hc_fn", "hc_scale")
_DENSE_MLP_SUFFIXES = ("mlp.gate_proj.weight", "mlp.up_proj.weight",
                       "mlp.down_proj.weight")
_MOE_SUFFIXES = (
    "mlp.experts.gate_up_proj",      # fused
    "mlp.experts.down_proj",         # fused
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    "mlp.shared_experts.gate_proj.weight",
    "mlp.shared_experts.up_proj.weight",
    "mlp.shared_experts.down_proj.weight",
)
_NORM_SUFFIXES = ("input_layernorm.weight", "post_attention_layernorm.weight")

_DFLY_FIXED = (
    "model.dfly_layers.confidence_head.proj.weight",
    "model.dfly_layers.confidence_head.proj.bias",
    "model.dfly_layers.final_norm.weight",
    "model.dfly_layers.hidden_correction.down_proj.weight",
    "model.dfly_layers.hidden_correction.embed_norm.weight",
    "model.dfly_layers.hidden_correction.gate_proj.weight",
    "model.dfly_layers.hidden_correction.hidden_norm.weight",
    "model.dfly_layers.hidden_correction.up_proj.weight",
    "model.dfly_layers.mtp_fusion.eh_proj.weight",
    "model.dfly_layers.mtp_fusion.enorm.weight",
    "model.dfly_layers.mtp_fusion.gate",
    "model.dfly_layers.mtp_fusion.hnorm.weight",
)
_DFLY_PER_LAYER = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "mlp.down_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
) + _MLA_SUFFIXES[:0] + (
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.learnable_sink_param",
    "self_attn.linear_gate.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_b_proj.weight",
)
_VIT_FIXED = (
    "vit.embeddings.patch_embedding.bias",
    "vit.embeddings.patch_embedding.weight",
    "vit.embeddings.position_embedding.weight",
    "vit.perceive.image_newline",
    "vit.perceive.norm.weight",
    # perceive MLP projections sit at indices 0 and 2 (index 1 is the
    # in-between activation module and carries no tensors).
    "vit.perceive.proj.0.bias", "vit.perceive.proj.0.weight",
    "vit.perceive.proj.2.bias", "vit.perceive.proj.2.weight",
)
_VIT_PER_LAYER = tuple(
    f"{mod}.{p}"
    for mod in ("input_layernorm", "post_attention_layernorm",
                "mlp.dense_4h_to_h", "mlp.dense_h_to_4h",
                "self_attn.k_proj", "self_attn.o_proj",
                "self_attn.q_proj", "self_attn.v_proj")
    for p in ("weight", "bias")
)


def _group(name):
    """(group, deferred) for one checkpoint tensor; raises on unknown names."""
    if name.startswith("vit."):
        return GROUP_VIT, False
    if name.startswith("model.dfly_layers."):
        return GROUP_DFLY, True
    if name in ("model.embed_tokens.weight",):
        return GROUP_EMBEDDING, False
    if name in ("lm_head.weight",):
        return GROUP_HEAD, False
    if name == "model.norm.weight" or name.endswith(_NORM_SUFFIXES):
        return GROUP_NORM, False
    if name.startswith("model.hc_head.") or ".hc_pre." in name:
        return GROUP_IHC, False
    if ".self_attn.indexer." in name:
        return GROUP_INDEXER, False
    if name.endswith(_GATE_SINK_SUFFIXES):
        return GROUP_GATE_SINK, False
    if ".self_attn." in name and name.endswith(_MLA_SUFFIXES):
        return GROUP_MLA, False
    if name.endswith(_MOE_SUFFIXES):
        return GROUP_MOE, False
    if name.endswith(_DENSE_MLP_SUFFIXES):
        return GROUP_DENSE_MLP, False
    raise ValueError(f"Unknown Flash tensor {name!r}")


DSA = "deepseek_sparse_attention"
INDEXER = tuple("self_attn.compressed_indexer." + suffix for suffix in (
    "key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape",
    "query_projection.weight", "head_weight_projection.weight", "key_norm.weight",
    "token_key_projection.weight", "token_key_norm.weight",
))
QUANTIZED = ("self_attn.linear_gate.weight", "self_attn.q_b_proj.weight",
             "self_attn.o_proj.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj")
DRAFT_QUANTIZED = QUANTIZED[:3] + _DENSE_MLP_SUFFIXES
COMMON = (_NORM_SUFFIXES + _GATE_SINK_SUFFIXES + _MLA_SUFFIXES
          + ("self_attn.post_proj_norm.weight",)
          + tuple(f"{carrier}.hc_pre.{p}" for carrier in _IHC_CARRIERS
                  for p in _IHC_PARAMS))
DENSE = _DENSE_MLP_SUFFIXES + ("mlp.post_fc2_norm.weight",)
MOE = _MOE_SUFFIXES + ("mlp.combine_output_norm.weight",
                              "mlp.routed_expert_up_proj.weight", "mlp.routed_expert_down_proj.weight")
GLOBAL = ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
          "model.hc_head.hc_head_fn", "model.hc_head.hc_head_base", "model.hc_head.hc_head_scale")


def engram_suffixes(heads, streams):
    names = ["lookup_table", "multi_head_embedding.embedding.weight",
             "value_proj.weight", "value_proj.bias", "unified_pre_gamma"]
    names.extend(f"lookup_per_head_norms.{h}.weight" for h in range(heads))
    for c in range(streams):
        names.extend((f"key_projs.{c}.weight", f"key_projs.{c}.bias",
                      f"norm_query.{c}.weight", f"norm_key.{c}.weight", f"unified_per_hc_scales.{c}"))
    return tuple("engram_layer." + n for n in names)


def expected_tensor_names(config, *, quantization="bf16"):
    if quantization not in {"bf16", "fp8"}:
        raise ValueError(f"Unsupported checkpoint quantization {quantization!r}")
    names = set(GLOBAL)
    fp8 = quantization == "fp8"
    for i in range(config.num_hidden_layers):
        kind = config.layer_types[i]
        if kind not in (DSA, "sliding_attention"):
            raise ValueError(f"Unknown attention type {kind!r}")
        leaves = COMMON + (INDEXER if kind == DSA else ())
        leaves += DENSE if i < config.first_k_dense_replace else MOE
        if fp8 and i >= config.first_k_dense_replace:
            leaves += tuple(n + "_scale_inv" for n in QUANTIZED)
        if i + 1 in config.engram["layer_ids"]:
            heads = config.engram["n_head_per_ngram"] * (config.engram["max_ngram_size"] - 1)
            leaves += engram_suffixes(heads, config.hc_mult)
        names.update(f"model.layers.{i}.{n}" for n in leaves)
    draft = config.dfly_config.get("dfly_num_hidden_layers", 0)
    if draft:
        names.update(_DFLY_FIXED)
    for i in range(draft):
        leaves = _DFLY_PER_LAYER + ("self_attn.post_proj_norm.weight",)
        if fp8:
            leaves += tuple(n + "_scale_inv" for n in DRAFT_QUANTIZED)
        names.update(f"model.dfly_layers.{i}.{n}" for n in leaves)
    if config.vision_config is not None:
        names.update(_VIT_FIXED)
        names.update(f"vit.layers.{i}.{n}" for i in range(config.vision_config.num_hidden_layers)
                     for n in _VIT_PER_LAYER)
    return names


def classify(name, load_dfly=False):
    if name in GLOBAL:
        return _group(name)
    if name in _DFLY_FIXED:
        return GROUP_DFLY, not load_dfly
    if name in _VIT_FIXED:
        return _group(name)
    match = re.fullmatch(r"(vit\.layers|model\.dfly_layers|model\.layers)\.(0|[1-9][0-9]*)\.(.+)", name)
    if match:
        family, layer, suffix = match.groups()
        leaf = suffix.removesuffix("_scale_inv")
        if family == "vit.layers" and int(layer) < 27 and suffix in _VIT_PER_LAYER:
            return GROUP_VIT, False
        if family == "model.dfly_layers" and int(layer) < 5:
            if suffix in _DFLY_PER_LAYER + ("self_attn.post_proj_norm.weight",) or (
                    suffix != leaf and leaf in DRAFT_QUANTIZED):
                return GROUP_DFLY, not load_dfly
        if family == "model.layers":
            if suffix in INDEXER:
                return GROUP_INDEXER, False
            if suffix in engram_suffixes(16, 4):
                return "engram", False
            if suffix in ("self_attn.post_proj_norm.weight", "mlp.combine_output_norm.weight",
                          "mlp.post_fc2_norm.weight"):
                return GROUP_NORM, False
            if suffix in MOE:
                return GROUP_MOE, False
            if suffix in COMMON + DENSE or (suffix != leaf and leaf in QUANTIZED):
                return _group(f"model.layers.{layer}.{leaf}")
    raise ValueError(f"Unknown HY4 Flash checkpoint tensor {name!r}")


def refuse_deferred_module(key, load_dfly=False):
    if load_dfly and (key in {GROUP_DFLY, "dfly", "model.dfly_layers"} or key.startswith("model.dfly_layers.")):
        return
    if (key in {GROUP_DFLY, "dfly", "model.dfly_layers"}
            or key.startswith(("dfly.", "model.dfly_layers."))):
        raise NotImplementedError(f"HY4 deferred weight group requested by key {key!r}")


def refuse_deferred_key(key, load_dfly=False):
    refuse_deferred_module(key, load_dfly)
    group, deferred = classify(key, load_dfly)
    if deferred:
        raise NotImplementedError(f"Deferred HY4 Flash group {group!r} requested by key {key!r}")


def audit(names, config, *, quantization="bf16"):
    counts = Counter(iter(names))
    expected = expected_tensor_names(config, quantization=quantization)
    problems = ([f"MISSING {n}" for n in sorted(expected - counts.keys())]
                + [f"UNEXPECTED {n}" for n in sorted(counts.keys() - expected)]
                + [f"DUPLICATE {n}" for n in counts if counts[n] > 1])
    if problems:
        raise ValueError(", ".join(problems))
    for name in counts:
        classify(name)
    return []
