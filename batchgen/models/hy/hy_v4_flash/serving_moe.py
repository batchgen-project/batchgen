"""Hopper grouped routed expert execution on the local latent-width expert shard."""
import torch
import torch.distributed as dist

from ..hy_v4.model import clamped_swiglu
from ..hy_v4.moe_tp_reshard import all_gather_rows, scatter_rows


# Same maximum input rows as the BF16 grouped backend. EP all-gather can
# expose a whole node's token rows to one rank before expert selection.
EXPERT_CHUNK_ROWS = 4096


def _grouped_fp8(x, weights, ids, experts):
    from batchgen.moe.grouped_fp8_deepgemm_moe import deepgemm_m_alignment, grouped_fp8_deepgemm_gemm
    from batchgen.quantization.act_quant import act_quant
    from batchgen_kernels.triton.fused_moe_bf16 import moe_align_block_size

    if not len(x):
        return x.new_empty((0, x.size(1)))
    w13, w2 = experts.gate_up_proj, experts.down_proj
    if (w2.dtype != torch.float8_e4m3fn or experts.gate_up_proj_scale_inv.dtype != torch.float32
            or experts.down_proj_scale_inv.dtype != torch.float32):
        raise ValueError("Grouped Flash experts require E4M3 matrices and FP32 runtime scales")
    align = deepgemm_m_alignment()
    if align != 128:
        raise ValueError(f"HY4 Flash planned Hopper grouped FP8 M alignment 128, got {align}")
    order, blocks, count = moe_align_block_size(ids, align, len(w2))
    rows = blocks.numel() * align
    order = torch.nn.functional.pad(order, (0, rows-order.numel()), value=ids.numel()).long()
    real = (order < ids.numel()) & (torch.arange(rows, device=x.device) < count)
    layout = torch.where(real, blocks.repeat_interleave(align), -1).int()
    token = order.clamp(0, ids.numel()-1) // ids.size(1)
    def gemm(inputs, matrix, scale):
        q, s = act_quant(inputs.contiguous())
        output = x.new_empty((rows, matrix.size(1)))
        return grouped_fp8_deepgemm_gemm(q, s, matrix, scale, output=output,
                                         grouped_layout=layout, x_scale_rows_major=True)
    gate, up = gemm(x[token], w13, experts.gate_up_proj_scale_inv).chunk(2, -1)
    act = clamped_swiglu(gate, up, 10.0)
    result = gemm(act.to(x.dtype), w2, experts.down_proj_scale_inv)
    # A single discarded sentinel receives padding. Every live slot is unique.
    ordered = x.new_zeros((ids.numel()+1, x.size(1)))
    ordered.index_copy_(0, torch.where(real, order, ids.numel()), result)
    return (ordered[:-1].view(*ids.shape, -1).float() * weights.unsqueeze(-1)).sum(1).bfloat16()


def routed_shard(x, weights, ids, experts, expert_start):
    local = (ids - expert_start).int()
    if experts.gate_up_proj.dtype == torch.float8_e4m3fn:
        if len(x) <= EXPERT_CHUNK_ROWS:
            return _grouped_fp8(x, weights, local, experts)
        out = torch.empty_like(x)
        for start in range(0, len(x), EXPERT_CHUNK_ROWS):
            rows = slice(start, start + EXPERT_CHUNK_ROWS)
            out[rows].copy_(_grouped_fp8(x[rows], weights[rows], local[rows], experts))
        return out
    if experts.gate_up_proj.dtype != torch.bfloat16 or experts.down_proj.dtype != torch.bfloat16:
        raise ValueError("LatentMoE requires native BF16 or block-FP8 projections")
    from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16
    return fused_moe_bf16(x, experts.gate_up_proj, experts.down_proj, weights, local,
                          swiglu_limit=10.0)


def latent_moe(module, hidden, *, ep_group, tp_group, tp_size, tp_rank, expert_start,
               rows_per_rank, experts):
    """Fixed-size rank buckets support zero-work DP ranks during capture and replay."""
    local = scatter_rows(hidden, tp_size, tp_rank)
    weights, ids = module.gate(local)
    x = module.routed_expert_down_proj(local)
    world = dist.get_world_size(ep_group) if ep_group is not None else 1
    if world > 1:
        if rows_per_rank < len(local):
            raise ValueError("EP exchange row capacity is smaller than the local shard")
        def gather(tensor):
            send = torch.nn.functional.pad(tensor, (0, 0, 0, rows_per_rank - len(local)))
            out = tensor.new_empty((world * rows_per_rank, tensor.size(1)))
            dist.all_gather_into_tensor(out, send.contiguous(), group=ep_group)
            return out
        partial = routed_shard(gather(x), gather(weights), gather(ids), experts, expert_start)
        combined = x.new_empty((rows_per_rank, x.size(1)))
        dist.reduce_scatter_tensor(combined, partial.contiguous(), group=ep_group)
        combined = combined[:len(local)]
    else:
        combined = routed_shard(x, weights, ids, experts, expert_start)
    result = module.routed_expert_up_proj(combined) + module.shared_experts(local)
    if tp_size > 1:
        result = all_gather_rows(result, len(hidden), tp_size, tp_rank, tp_group)
    return module.combine_output_norm(result)
