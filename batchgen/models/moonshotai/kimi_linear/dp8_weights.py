# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Reconstruct K3.1 DP8 modules from immutable resident TP8 shards.

The strategy manager owns the arena and swaps bindings. Only the mapped,
idle prefill recurrent pool may be used for column gather scratch.
"""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from batchgen.cuda_graph.vmm_arena import _CARVE_ALIGN_BYTES, _round_up

from . import serving_modules as serving
from .k3.tensor_map import k3_module_shapes

_TP = 8
_KDA = ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj")
_MLP = ("gate_proj", "up_proj")
_DSA_FRONT = ("q_a_proj", "kv_a_proj_with_mqa", "g_proj", "indexer.wk")
_DSA_QA = ("q_b_proj", "indexer.wq_b")


def _modules(psm):
    """Declare each replacement once for both sizing and construction."""
    cfg = psm.loaded_model_config
    shapes, _, overrides = k3_module_shapes(cfg)
    shapes["kda_attn"]["A_log"] = [cfg.kda_num_heads]  # TP loader strips checkpoint padding
    model = psm.model
    h, latent = cfg.hidden_size, cfg.routed_expert_hidden_size
    vocab = {"weight": (cfg.vocab_size, h)}
    yield model.model, "embed_tokens", None, vocab, {}, (), False
    yield model, "lm_head", None, vocab, {}, (), False
    if len(model.model.layers) != cfg.num_hidden_layers:
        raise ValueError("DP8 decode layer count disagrees with configuration")
    for i, layer in enumerate(model.model.layers):
        kda = cfg.is_kda_layer(i)
        kind = "kda_attn" if kda else "attn"
        yield (layer.self_attn, "module", i, shapes[kind], overrides.get(kind, {}),
               _KDA if kda else (), False)
        if i < cfg.first_k_dense_replace:
            width = cfg.intermediate_size
            dense = {"gate_proj.weight": (width, h), "up_proj.weight": (width, h),
                     "down_proj.weight": (h, width)}
            yield layer, "mlp", i, dense, {}, _MLP, False
            continue
        moe = layer.block_sparse_moe
        yield moe, "shared_experts", i, shapes["shared_expert"], {}, _MLP, False
        for name, shape in (("routed_expert_down_proj", (latent, h)),
                            ("routed_expert_up_proj", (h, latent))):
            yield moe, name, i, {"weight": shape}, {}, (), not psm._latent_projections_sharded()


def _axis(name, replicated, replicate_q):
    base = name.split(".")[0]
    if replicated or base in ("q_a_proj", "q_a_layernorm", "kv_a_proj_with_mqa",
                               "kv_a_layernorm", "indexer", "o_norm", "f_a_proj"):
        return None
    if base == "q_b_proj" and replicate_q:
        return None
    return 1 if base in ("o_proj", "down_proj") else 0


def _slab(shapes, fused):
    sizes = tuple(shapes[name + ".weight"][0] for name in fused)
    main = _round_up(sum(sizes[:-1]), 16) if fused == _KDA else sizes[0]
    return sizes, main, (main + sizes[-1], shapes[fused[0] + ".weight"][1])


def _dsa_slabs(shapes, overrides):
    """Return (front_names, qa_names) BF16 projection slabs for a DP8 MLA layer.

    Slab 1 fuses BF16 input projections [q_a_proj | kv_a_proj_with_mqa | g_proj |
    indexer.wk] (keeping indexer.weights_proj separate for exact FP32 head-gate
    accumulation). Slab 2 fuses [q_b_proj | indexer.wq_b].
    """
    front = tuple(
        name for name in _DSA_FRONT
        if (name + ".weight") in shapes
        and overrides.get(name + ".weight", torch.bfloat16) == torch.bfloat16
    )
    qa = tuple(
        name for name in _DSA_QA
        if (name + ".weight") in shapes
        and overrides.get(name + ".weight", torch.bfloat16) == torch.bfloat16
    )
    return (front if len(front) >= 2 else ()), (qa if len(qa) >= 2 else ())


def _dsa_slab_spec(shapes, names):
    sizes = tuple(int(shapes[name + ".weight"][0]) for name in names)
    return sizes, (sum(sizes), int(shapes[names[0] + ".weight"][1]))


def _param_base(name):
    return name[:-7] if name.endswith(".weight") else ""


def _moe_gate_weight(moe, cfg):
    gate = getattr(moe, "gate", None)
    weight = getattr(gate, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.is_meta
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (int(cfg.n_routed_experts), int(cfg.hidden_size))
    ):
        return None
    return weight


def dp8_arena_bytes(psm, slots):
    """Exact end offset before driver chunk rounding, in actual carve order."""
    cfg = psm.loaded_model_config
    layers = sum(cfg.is_kda_layer(i) for i in range(cfg.num_hidden_layers))
    rows = layers * (slots + 1) * cfg.kda_num_heads * cfg.kda_head_dim
    size = rows * cfg.kda_head_dim * 4

    def add(nbytes):
        nonlocal size
        size = _round_up(size, _CARVE_ALIGN_BYTES) + nbytes

    add(rows * 3 * (cfg.kda_conv_size - 1) * 2)
    for owner, attr, _, shapes, overrides, fused, replicated in _modules(psm):
        if fused:
            add(math.prod(_slab(shapes, fused)[2]) * 2)
            for name, shape in shapes.items():
                if name.split(".")[0] in fused:
                    continue
                if _axis(name, replicated, psm._dcp_replicate_q_proj) is not None:
                    add(math.prod(shape) * overrides.get(name, torch.bfloat16).itemsize)
            continue
        if attr == "module":
            front, qa = _dsa_slabs(shapes, overrides)
            slab_bases = set(front) | set(qa)
            if front:
                add(math.prod(_dsa_slab_spec(shapes, front)[1]) * 2)
            if qa:
                add(math.prod(_dsa_slab_spec(shapes, qa)[1]) * 2)
            for name, shape in shapes.items():
                if _param_base(name) in slab_bases:
                    continue
                if _axis(name, replicated, psm._dcp_replicate_q_proj) is not None:
                    add(math.prod(shape) * overrides.get(name, torch.bfloat16).itemsize)
            continue
        if attr == "routed_expert_down_proj" and _moe_gate_weight(owner, cfg) is not None:
            add((int(cfg.n_routed_experts) + int(cfg.routed_expert_hidden_size))
                * int(cfg.hidden_size) * 2)
            continue
        for name, shape in shapes.items():
            if _axis(name, replicated, psm._dcp_replicate_q_proj) is not None:
                add(math.prod(shape) * overrides.get(name, torch.bfloat16).itemsize)
    return size


@dataclass
class _Source:
    # Graph preparation can rebind latent/shared parameters into a fused slab.
    # Keep the module, not a view that pins the superseded storage.
    module: nn.Module
    name: str
    label: str
    shape: tuple
    dtype: torch.dtype
    device: torch.device

    def read(self):
        src = self.module.get_parameter(self.name).detach()
        if (src.shape != self.shape or src.dtype != self.dtype or not src.is_contiguous()
                or src.device != self.device):
            raise ValueError(f"DP8 {self.label} expected contiguous {self.shape} "
                             f"{self.dtype} on {self.device}, got {src.shape} {src.dtype} "
                             f"on {src.device} stride={src.stride()}")
        return src


@dataclass
class DP8PrefillWeightBundle:
    bindings: list
    transfers: list

    @torch.no_grad()
    def refill(self, tp_group, scratch_bytes_view):
        if dist.get_world_size(tp_group) != _TP:
            raise ValueError("DP8 refill requires a TP8 group")
        scratch = scratch_bytes_view
        if (scratch.dtype != torch.uint8 or not scratch.is_contiguous()
                or scratch.device != self.transfers[0][0].device
                or scratch.numel() < max(dst.nbytes for dst, _, axis in self.transfers if axis == 1)):
            raise ValueError("Invalid DP8 recurrent scratch storage")
        scratch = scratch.view(-1)
        # Complete validation on this rank before entering the collective sequence.
        sources = [source.read() for _, source, _ in self.transfers]
        for (dst, _, axis), src in zip(self.transfers, sources):
            if axis is None:
                dst.copy_(src)
            elif axis == 0:
                dist.all_gather_into_tensor(dst, src, group=tp_group)
            else:
                m, n = src.shape
                ranks = scratch[:dst.nbytes].view(src.dtype).view(_TP, m, n)
                dist.all_gather_into_tensor(ranks.view(-1, n), src, group=tp_group)
                # Reshaping the permuted source would allocate a full temporary.
                dst.view(m, _TP, n).copy_(ranks.permute(1, 0, 2))


def build_dp8_prefill_bundle(psm, arena):
    """Validate and bind all source views before the first collective."""
    from .model import KimiKDAAttention, KimiMLAAttention, KimiMLP

    class _PrefillKDA(KimiKDAAttention):
        kda_prefill_serving = serving.kda_prefill_serving

    class _PrefillMLA(KimiMLAAttention):
        mla_prefill_nope = serving.mla_prefill_nope
        mla_prefill_nope_prepacked = serving.mla_prefill_nope_prepacked
        mla_materialize_pool_segment = serving.mla_materialize_pool_segment
        dsa_materialize_pool_segment_index_keys = serving.dsa_materialize_pool_segment_index_keys

    cfg = psm.loaded_model_config
    bundle = DP8PrefillWeightBundle([], [])
    for owner, attr, idx, shapes, overrides, fused, replicated in _modules(psm):
        decode = getattr(owner, attr)
        with torch.device("meta"):
            if attr == "module":
                module = (_PrefillKDA if fused else _PrefillMLA)(cfg, idx)
                module.attn_tp_size, module.attn_tp_rank, module.attn_tp_group = 1, 0, None
            elif fused:
                module = KimiMLP(cfg, intermediate_size=shapes["gate_proj.weight"][0])
            elif attr == "embed_tokens":
                module = nn.Embedding(*shapes["weight"], padding_idx=getattr(decode, "padding_idx", None))
            else:
                module = nn.Linear(*reversed(shapes["weight"]), bias=False)
                if attr == "lm_head":
                    module.register_forward_pre_hook(psm._lm_head_forward_pre_hook)
        if set(dict(module.named_parameters())) != set(shapes):
            raise ValueError(f"DP8 {idx}.{attr} parameter set mismatch")
        views = {}
        if fused:
            sizes, main, shape = _slab(shapes, fused)
            slab = arena.carve(shape, torch.bfloat16)
            if fused == _KDA:
                module.Hl = module.num_heads
                module.register_buffer("_kda_decode_fused_weight", slab, persistent=False)
                module._kda_decode_fused_sizes = sizes[:-1]
                module._kda_decode_main_rows = main
            else:
                module._gate_up_fused = slab
            offset = 0
            for base, width in zip(fused, sizes):
                if base == fused[-1]:
                    offset = main
                views[base + ".weight"] = slab.narrow(0, offset, width)
                offset += width
        elif attr == "module":
            front, qa = _dsa_slabs(shapes, overrides)
            if front:
                front_sizes, front_shape = _dsa_slab_spec(shapes, front)
                front_slab = arena.carve(front_shape, torch.bfloat16)
                module.register_buffer("_dsa_prefill_front_weight", front_slab, persistent=False)
                module._dsa_prefill_front_sizes = front_sizes
                module._dsa_prefill_front_names = front
                offset = 0
                for base, width in zip(front, front_sizes):
                    views[base + ".weight"] = front_slab.narrow(0, offset, width)
                    offset += width
            if qa:
                qa_sizes, qa_shape = _dsa_slab_spec(shapes, qa)
                qa_slab = arena.carve(qa_shape, torch.bfloat16)
                module.register_buffer("_dsa_prefill_qa_weight", qa_slab, persistent=False)
                module._dsa_prefill_qa_sizes = qa_sizes
                offset = 0
                for base, width in zip(qa, qa_sizes):
                    views[base + ".weight"] = qa_slab.narrow(0, offset, width)
                    offset += width
        elif attr == "routed_expert_down_proj" and _moe_gate_weight(owner, cfg) is not None:
            n_experts = int(cfg.n_routed_experts)
            latent = int(cfg.routed_expert_hidden_size)
            hidden = int(cfg.hidden_size)
            front_slab = arena.carve((n_experts + latent, hidden), torch.bfloat16)
            gate_source = _Source(
                owner.gate, "weight", f"{idx}.block_sparse_moe.gate.weight",
                (n_experts, hidden), torch.bfloat16, torch.device(arena.device),
            )
            gate_source.read()
            bundle.transfers.append((front_slab.narrow(0, 0, n_experts), gate_source, None))
            views["weight"] = front_slab.narrow(0, n_experts, latent)
            module.register_buffer("front_weight", front_slab, persistent=False)

        for name, shape in shapes.items():
            axis = _axis(name, replicated, psm._dcp_replicate_q_proj)
            dtype = overrides.get(name, torch.bfloat16)
            expected = list(shape)
            if axis is not None:
                if expected[axis] % _TP:
                    raise ValueError(f"Cannot shard {name} {shape} across TP8")
                expected[axis] //= _TP
            source = _Source(decode, name, f"{idx}.{attr}.{name}", tuple(expected),
                             dtype, torch.device(arena.device))
            src = source.read()
            dst = views.get(name)
            if dst is None:
                dst = src if axis is None else arena.carve(shape, dtype)
            if dst is not src:
                bundle.transfers.append((dst, source, axis))
            parent, _, leaf = name.rpartition(".")
            module.get_submodule(parent)._parameters[leaf] = nn.Parameter(dst, requires_grad=False)
        bundle.bindings.append((owner, attr, module.eval()))
    return bundle
