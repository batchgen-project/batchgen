"""Serialized HY4 Flash inventory. Auxiliary weights belong to the full manifest only."""

import re
from collections import Counter

from ..hy_v4 import weight_map as shared
from ..hy_v4.weight_map import GROUP_DFLY, GROUP_VIT

DSA = "deepseek_sparse_attention"
INDEXER = tuple("self_attn.compressed_indexer." + suffix for suffix in (
    "key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape",
    "query_projection.weight", "head_weight_projection.weight", "key_norm.weight",
    "token_key_projection.weight", "token_key_norm.weight",
))
QUANTIZED = ("self_attn.linear_gate.weight", "self_attn.q_b_proj.weight",
             "self_attn.o_proj.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj")
DRAFT_QUANTIZED = QUANTIZED[:3] + shared._DENSE_MLP_SUFFIXES
COMMON = (shared._NORM_SUFFIXES + shared._GATE_SINK_SUFFIXES + shared._MLA_SUFFIXES
          + ("self_attn.post_proj_norm.weight",)
          + tuple(f"{carrier}.hc_pre.{p}" for carrier in shared._IHC_CARRIERS
                  for p in shared._IHC_PARAMS))
DENSE = shared._DENSE_MLP_SUFFIXES + ("mlp.post_fc2_norm.weight",)
MOE = shared._MOE_SUFFIXES + ("mlp.combine_output_norm.weight",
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
        names.update(shared._DFLY_FIXED)
    for i in range(draft):
        leaves = shared._DFLY_PER_LAYER + ("self_attn.post_proj_norm.weight",)
        if fp8:
            leaves += tuple(n + "_scale_inv" for n in DRAFT_QUANTIZED)
        names.update(f"model.dfly_layers.{i}.{n}" for n in leaves)
    names.update(shared._VIT_FIXED)
    names.update(f"vit.layers.{i}.{n}" for i in range(27) for n in shared._VIT_PER_LAYER)
    return names


def classify(name):
    if name in GLOBAL:
        return shared.classify(name)
    if name in shared._VIT_FIXED:
        return GROUP_VIT, True
    if name in shared._DFLY_FIXED:
        return shared.classify(name)
    match = re.fullmatch(r"(vit\.layers|model\.dfly_layers|model\.layers)\.(0|[1-9][0-9]*)\.(.+)", name)
    if match:
        family, layer, suffix = match.groups()
        leaf = suffix.removesuffix("_scale_inv")
        if family == "vit.layers" and int(layer) < 27 and suffix in shared._VIT_PER_LAYER:
            return GROUP_VIT, True
        if family == "model.dfly_layers" and int(layer) < 5:
            if suffix in shared._DFLY_PER_LAYER + ("self_attn.post_proj_norm.weight",) or (
                    suffix != leaf and leaf in DRAFT_QUANTIZED):
                return GROUP_DFLY, True
        if family == "model.layers":
            if suffix in INDEXER:
                return shared.GROUP_INDEXER, False
            if suffix in engram_suffixes(16, 4):
                return "engram", False
            if suffix in ("self_attn.post_proj_norm.weight", "mlp.combine_output_norm.weight",
                          "mlp.post_fc2_norm.weight"):
                return shared.GROUP_NORM, False
            if suffix in MOE:
                return shared.GROUP_MOE, False
            if suffix in COMMON + DENSE or (suffix != leaf and leaf in QUANTIZED):
                return shared.classify(f"model.layers.{layer}.{leaf}")
    raise ValueError(f"Unknown HY4 Flash checkpoint tensor {name!r}")


def refuse_deferred_key(key):
    if key in {GROUP_DFLY, GROUP_VIT, "vit", "dfly", "model.dfly_layers"}:
        shared.refuse_deferred_key(key)
    group, deferred = classify(key)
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
