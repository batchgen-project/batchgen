"""GLM FP8 grouped decode contract for Hopper and Blackwell."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from batchgen.ops.moe.grouped_fp8_deepgemm_moe import (
    build_grouped_layout, deepgemm_m_alignment, grouped_fp8_deepgemm_gemm,
)
from .moe_ragged import act_quant_ragged


def uses_native_grouped(device):
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


def decode_row_alignment(device):
    return deepgemm_m_alignment() if uses_native_grouped(device) else 64


def native_grouped_decode(moe, buffers, counts, cu_seqlens):
    """Three native FP8 grouped projections with device-resident row validity.

    The same dispatch alignment sizes the workspace and marks the row map.
    Padding never participates in combine; no expert count is read on the host.
    Both separate gate/up and the DeepEP fused weight layout are supported.
    """
    rows = buffers.dispatched_x.shape[0]
    alignment = deepgemm_m_alignment()
    layout = build_grouped_layout(counts, cu_seqlens, rows, alignment, validate=False)
    act_quant_ragged(buffers.dispatched_x, counts, cu_seqlens,
                     buffers.x_fp8, buffers.x_scale, row_align=alignment)

    def gemm(x, scales, weight, weight_scale, output):
        n, k = weight.shape[-2:]
        return grouped_fp8_deepgemm_gemm(
            x.view(torch.float8_e4m3fn), scales,
            weight.view(torch.float8_e4m3fn),
            weight_scale[:, :(n + 127) // 128, :(k + 127) // 128].contiguous(),
            output=output, grouped_layout=layout,
        )

    if moe.fp8_gate_up_fused:
        combined = torch.empty((rows, buffers.intermediate.shape[1] * 2),
                               dtype=torch.bfloat16, device=buffers.dispatched_x.device)
        gemm(buffers.x_fp8, buffers.x_scale, moe.fp8_gate_up_w3d,
             moe.fp8_gate_up_ws3d, combined)
        gate, up = combined.chunk(2, dim=-1)
    else:
        gate, up = torch.empty_like(buffers.intermediate), torch.empty_like(buffers.intermediate)
        gemm(buffers.x_fp8, buffers.x_scale, moe.fp8_gate_w3d, moe.fp8_gate_ws3d, gate)
        gemm(buffers.x_fp8, buffers.x_scale, moe.fp8_up_w3d, moe.fp8_up_ws3d, up)
    torch.mul(F.silu(gate), up, out=buffers.intermediate)
    act_quant_ragged(buffers.intermediate, counts, cu_seqlens,
                     buffers.inter_fp8, buffers.inter_scale, row_align=alignment)
    gemm(buffers.inter_fp8, buffers.inter_scale, moe.fp8_down_w3d,
         moe.fp8_down_ws3d, buffers.expert_out)


def sm120_pack_experts(gate, gate_scale, up, up_scale, down, down_scale):
    """Pack leased views in logical expert order, interleaving gate/up per expert."""
    from types import SimpleNamespace

    count = len(gate)
    if not count or any(len(x) != count for x in (gate_scale, up, up_scale, down, down_scale)):
        raise ValueError("SM120 requires one gate/up/down weight and scale per expert")

    def interleave(left, right):
        return torch.stack([t for pair in zip(left, right) for t in pair]).view(
            count, 2 * left[0].shape[0], left[0].shape[1],
        )

    return SimpleNamespace(
        gate_up_proj=interleave(gate, up),
        gate_up_proj_scale_inv=interleave(gate_scale, up_scale),
        down_proj=torch.stack(down),
        down_proj_scale_inv=torch.stack(down_scale),
    )


def sm120_grouped_moe(x, weights, local_ids, experts):
    """GLM-5.3 uses unclamped SiLU. The kernel ignores non-local route IDs."""
    from .fp8_backend import require_sm120_kernel

    sm120_grouped_fp8_moe = require_sm120_kernel("sm120_grouped_fp8_moe")

    if (experts.gate_up_proj_scale_inv.dtype != torch.float32
            or experts.down_proj_scale_inv.dtype != torch.float32):
        raise ValueError("SM120 grouped MoE requires native FP32 block scales")
    return sm120_grouped_fp8_moe(x, weights, local_ids, experts, swiglu_limit=None)


def sm120_decode_moe(moe, x, weights, global_ids):
    """Use bound resident stacks, or pack the complete local shard on device."""
    from types import SimpleNamespace

    start = moe.routed_expert_start_idx
    if moe._fp8_blockwise_ready:
        if not moe.fp8_gate_up_fused:
            raise RuntimeError("SM120 requires resident fused gate/up expert stacks")
        experts = SimpleNamespace(
            gate_up_proj=moe.fp8_gate_up_w3d,
            gate_up_proj_scale_inv=moe.fp8_gate_up_ws3d,
            down_proj=moe.fp8_down_w3d,
            down_proj_scale_inv=moe.fp8_down_ws3d,
        )
    else:
        if not moe.enable_ep_offloading:
            raise RuntimeError("SM120 decode requires resident stacks or explicit EP offloading")
        experts = _sm120_stage_local_experts(moe)
    return sm120_grouped_moe(x, weights, global_ids - start, experts)


def _sm120_stage_local_experts(moe):
    """Lease all streamed slots without inspecting device-side expert counts.

    The core engine records a release event on this stream after the copies.
    The grouped kernel reads the packed tensors, never the retired slots.
    """
    if moe.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SM120 graph capture requires fully resident experts")
    local = moe.experts[moe.routed_expert_start_idx:moe.routed_expert_end_idx]
    keys = []
    views = ([], [], [], [], [], [])
    try:
        for expert in local:
            if expert.persistent:
                projections = (expert.cached_gate, expert.cached_up, expert.cached_down)
            else:
                leased = expert.load_weights(expert.module_key)
                keys.append(expert.module_key)
                projections = (leased["gate_proj.weight"], leased["up_proj.weight"], leased["down_proj.weight"])
            for i, name in enumerate(("gate_proj", "up_proj", "down_proj")):
                views[2 * i].append(projections[i])
                views[2 * i + 1].append(expert.weight_dequant_scale[name + ".weight_scale_inv"])
        return sm120_pack_experts(*views)
    finally:
        if keys:
            local[0].core_engine.free_weights_buffers_async(keys)
