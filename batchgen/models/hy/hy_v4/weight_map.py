"""HY4 A49B checkpoint tensor map — executable spec + classifier (e6).

`expected_tensor_names(cfg)` generates the EXACT set of tensor names the
release checkpoint ships (verified 1:1 against model.safetensors.index.json
of tencent/Hy4 on 2026-11-30: 2710 names; inventory doc:
knowledge/.../hy4-a49b-model-support/e6-tensor-inventory-a49b.md).
`classify(name)` assigns every tensor to an engine consumer group or an
explicit DEFERRED group (DFly unless opted in). Anything that fits
neither raises — a checkpoint with unknown tensors must fail staging (e2),
never load partially.

Mapping facts that differ from GLM-5 (carry them, do not assume):
- indexer.k_norm has a BIAS (GLM-5's is bias-free);
- router ships mlp.gate.e_score_correction_bias (noaux_tc family);
- experts are FUSED (gate_up_proj / down_proj), layout check at e7;
- iHC has per-layer attn+mlp carriers plus a top-level hc_head;
- indexer tensors exist ONLY on layers whose indexer_types entry is "full".
"""

import re
from typing import Iterable, List, Set, Tuple

from .fp8_config import is_block_weight

# (group, deferred) classification result groups:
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
_INDEXER_SUFFIXES = (
    "self_attn.indexer.wq_b.weight",
    "self_attn.indexer.wk.weight",
    "self_attn.indexer.weights_proj.weight",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias",   # bias present on HY4 (not on GLM-5)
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


def expected_tensor_names(cfg) -> Set[str]:
    """The exact tensor-name set of the release checkpoint, from the config."""
    names: Set[str] = {
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
        "model.hc_head.hc_head_base", "model.hc_head.hc_head_fn",
        "model.hc_head.hc_head_scale",
    }
    for i in range(cfg.num_hidden_layers):
        base = f"model.layers.{i}"
        for s in _NORM_SUFFIXES + _MLA_SUFFIXES + _GATE_SINK_SUFFIXES:
            names.add(f"{base}.{s}")
        for carrier in _IHC_CARRIERS:
            for p in _IHC_PARAMS:
                names.add(f"{base}.{carrier}.hc_pre.{p}")
        if cfg.indexer_types[i] == "full":
            for s in _INDEXER_SUFFIXES:
                names.add(f"{base}.{s}")
        if i < cfg.first_k_dense_replace:
            for s in _DENSE_MLP_SUFFIXES:
                names.add(f"{base}.{s}")
        else:
            for s in _MOE_SUFFIXES:
                names.add(f"{base}.{s}")
    dfly_layers = int(cfg.dfly_config.get("dfly_num_hidden_layers", 0) or 0)
    if dfly_layers:
        names.update(_DFLY_FIXED)
        for i in range(dfly_layers):
            for s in _DFLY_PER_LAYER:
                names.add(f"model.dfly_layers.{i}.{s}")
    if cfg.vision_config is not None:
        names.update(_VIT_FIXED)
        names.update(f"vit.layers.{i}.{leaf}"
                     for i in range(cfg.vision_config.num_hidden_layers)
                     for leaf in _VIT_PER_LAYER)
    if cfg.quantization == "fp8":
        for i in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
            base = f"model.layers.{i}.mlp.experts"
            names.remove(f"{base}.gate_up_proj")
            names.remove(f"{base}.down_proj")
            names.update(
                f"{base}.{expert}.{proj}.weight"
                for expert in range(cfg.n_routed_experts)
                for proj in ("gate_proj", "up_proj", "down_proj")
            )
        names.update({name + "_scale" for name in names if is_block_weight(name)})
    elif cfg.quantization != "bf16":
        raise ValueError(f"unsupported HY4 inventory precision {cfg.quantization!r}")
    return names


def attention_module_type(config, layer):
    """Attention leases share a ring only when all tensor fields match."""
    return "attn_fp8" if config.quantization == "fp8" and layer >= config.first_k_dense_replace else "attn"


def classify(name: str, load_dfly: bool = False) -> Tuple[str, bool]:
    """(group, deferred) for one checkpoint tensor; raises on unknown names."""
    if name.endswith(".weight_scale") and is_block_weight(name.removesuffix("_scale")):
        return classify(name.removesuffix("_scale"), load_dfly=load_dfly)
    if re.fullmatch(r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight", name):
        return GROUP_MOE, False
    if name.startswith("vit."):
        match = re.fullmatch(r"vit\.layers\.(\d+)\.(.+)", name)
        if name in _VIT_FIXED or (match and int(match[1]) < 40 and match[2] in _VIT_PER_LAYER):
            return GROUP_VIT, False
        raise ValueError(f"hy_v4 weight_map: unknown checkpoint tensor {name!r}")
    if name.startswith("model.dfly_layers."):
        return GROUP_DFLY, not load_dfly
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
    raise ValueError(
        f"hy_v4 weight_map: unknown checkpoint tensor {name!r} — refusing to "
        f"load a checkpoint with unmapped tensors (e2/e6 gate).")


def expected_header_dtype(name, group, quantization=None):
    """Allowed on-disk precision shared by raw and converted loaders."""
    if group == GROUP_DFLY:
        # All draft tensors, including sinks, retain their released precision.
        return ("BF16", "F32")
    if quantization == "fp8":
        if name.endswith(".weight_scale"):
            return ("F32",)
        if is_block_weight(name):
            return ("F8_E4M3",)
        if ".self_attn.indexer.k_norm." in name:
            return ("BF16",)
    if group == GROUP_IHC or name.endswith(".learnable_sink_param") or name.endswith(
        ".mlp.gate.e_score_correction_bias"
    ):
        # Released-FP32 tensors stay FP32 (K7): iHC carriers, main-model
        # softmax sinks, and the router's selection-bias vector.
        return ("F32",)
    if ".self_attn.indexer.k_norm." in name:
        # The indexer binds normalization weights at their checkpoint dtype.
        return ("BF16", "F32")
    return ("BF16",)


def refuse_deferred_key(key: str, load_dfly: bool = False) -> None:
    if key in ("dfly", GROUP_DFLY, "model.dfly_layers") or key.startswith(
        ("dfly.", "model.dfly_layers.")
    ):
        if load_dfly:
            return
        group = "dfly"
    else:
        return
    raise NotImplementedError(f"HY4 deferred weight group {group!r} requested by key {key!r}")


def refuse_deferred_requests(
    keys: str | Iterable[str] | None, load_dfly: bool = False,
) -> None:
    if isinstance(keys, str):
        keys = (keys,)
    for key in keys or ():
        refuse_deferred_key(key, load_dfly=load_dfly)


def audit(names: Iterable[str], cfg) -> List[str]:
    """Full-partition accounting: every expected name present, no extras,
    every name classified. Returns the sorted list of problems (empty = ok)."""
    actual = set(names)
    expected = expected_tensor_names(cfg)
    problems = []
    for n in sorted(expected - actual):
        problems.append(f"MISSING {n}")
    for n in sorted(actual - expected):
        problems.append(f"UNEXPECTED {n}")
    for n in sorted(actual & expected):
        classify(n)  # raises on gaps in the classifier itself
    return problems
