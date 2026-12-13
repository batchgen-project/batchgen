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
