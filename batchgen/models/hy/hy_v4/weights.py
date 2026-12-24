"""HY4 A49B checkpoint -> eager module weight loading (e6).

Consumes tensors under their CHECKPOINT names (weight_map.py is the name
authority) and places them onto HyV4ForCausalLM parameters. Renames that
differ from a plain attribute match:

  - iHC carriers: checkpoint `...hc_attn_layer.hc_pre.hc_fn` (no .weight
    suffix) -> module `...hc_attn_layer.hc_fn.weight`; same for hc_mlp_layer
    and the top-level hc_head (`hc_head_fn` -> `hc_head.hc_head_fn.weight`).
  - Fused experts: `mlp.experts.gate_up_proj` [E, 2m, h] ->
    `mlp.experts_gate_up`; `mlp.experts.down_proj` [E, h, m] ->
    `mlp.experts_down` (layout oracle: e7).

Deferred groups (indexer = sparse-serving slice; dfly drafter; vision
tower on a text-only model) are collected, never silently dropped. Unknown names raise via
weight_map.classify. Loading finishes only if every non-deferred module
parameter was written exactly once (fail loud on gaps and duplicates).
"""

from typing import Dict, List, Tuple

import torch

from batchgen.models.hy.hy_v4.weight_map import (
    GROUP_INDEXER,
    GROUP_VIT,
    classify,
    expected_header_dtype,
)

_HC_SUFFIX_RENAMES = {
    "hc_fn": "hc_fn.weight",
    "hc_base": "hc_base",
    "hc_scale": "hc_scale",
}


def _target_name(ckpt_name: str) -> str:
    """Checkpoint tensor name -> module parameter path on HyV4ForCausalLM."""
    name = ckpt_name + "_inv" if ckpt_name.endswith(".weight_scale") else ckpt_name
    if name.startswith("model.hc_head."):
        leaf = name.rsplit(".", 1)[1]
        if leaf == "hc_head_fn":
            return "model.hc_head.hc_head_fn.weight"
        return f"model.hc_head.{leaf}"
    for carrier in (".hc_attn_layer.hc_pre.", ".hc_mlp_layer.hc_pre."):
        if carrier in name:
            prefix, leaf = name.split(carrier)
            renamed = _HC_SUFFIX_RENAMES[leaf]
            return f"{prefix}{carrier.replace('.hc_pre.', '.')}{renamed}"
    for proj in ("gate_proj", "up_proj", "down_proj"):
        marker = f"mlp.shared_experts.{proj}.weight"
        if name.endswith(marker):
            return name.replace(f"mlp.shared_experts.{proj}",
                                f"mlp.shared_{proj}")
    if name.endswith("mlp.experts.gate_up_proj"):
        return name.replace("mlp.experts.gate_up_proj", "mlp.experts_gate_up")
    if name.endswith("mlp.experts.down_proj"):
        return name.replace("mlp.experts.down_proj", "mlp.experts_down")
    return name


def load_eager_state(model: torch.nn.Module,
                     tensors: Dict[str, torch.Tensor],
                     ) -> Tuple[int, List[str]]:
    """Load checkpoint-named tensors onto the eager model.

    Returns (loaded_count, deferred_names). Raises on unknown names, on a
    checkpoint tensor whose target parameter does not exist, on shape
    mismatch, and on any non-deferred model parameter left unwritten.
    """
    params = dict(model.named_parameters())
    written = set()
    deferred: List[str] = []
    loaded = 0
    for ckpt_name, tensor in tensors.items():
        group, is_deferred = classify(ckpt_name)
        if is_deferred or group == GROUP_INDEXER or (group == GROUP_VIT and not hasattr(model, "vit")):
            deferred.append(ckpt_name)
            continue
        target = _target_name(ckpt_name)
        if target not in params:
            raise KeyError(
                f"hy_v4 load: checkpoint tensor {ckpt_name!r} maps to "
                f"{target!r}, which is not a model parameter.")
        param = params[target]
        if tuple(param.shape) != tuple(tensor.shape):
            raise ValueError(
                f"hy_v4 load: shape mismatch for {ckpt_name!r} -> {target!r}: "
                f"param {tuple(param.shape)} vs tensor {tuple(tensor.shape)}.")
        if target in written:
            raise ValueError(f"hy_v4 load: {target!r} written twice.")
        with torch.no_grad():
            if model.config.quantization == "fp8":
                dtype, = expected_header_dtype(ckpt_name, group, "fp8")
                expected = {"F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32,
                            "BF16": torch.bfloat16}[dtype]
                if tensor.dtype != expected:
                    raise ValueError(f"HY4 tensor {ckpt_name} expected {expected}, got {tensor.dtype}")
                if param.dtype != expected:
                    param.requires_grad_(False)
                    param.data = torch.empty_like(param, dtype=expected)
            param.copy_(tensor)
        written.add(target)
        loaded += 1

    missing = sorted(set(params) - written)
    if missing:
        raise ValueError(
            f"hy_v4 load: {len(missing)} model parameters never written "
            f"(first: {missing[:5]}). A partial load must fail, not serve.")
    return loaded, deferred
