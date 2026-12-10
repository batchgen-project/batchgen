"""Hopper grouped routed expert execution on the local latent-width expert shard."""
import torch
import torch.distributed as dist

from ..hy_v4.fused_ops import pack_router_tokens, unpack_router_tokens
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


def routed_shard(x, weights, local, experts):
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
    # The chunked GEMM leaves non-local slots unwritten; zero weights mask their loads.
    local_mask = (local >= 0) & (local < len(experts.down_proj))
    local_weights = torch.where(local_mask, weights, 0.0)
    return fused_moe_bf16(x, experts.gate_up_proj, experts.down_proj, local_weights, local,
                          swiglu_limit=10.0)


def latent_moe(module, hidden, *, ep_group, tp_group, tp_size, tp_rank, expert_start,
               rows_per_rank, experts, live_mask=None):
    """Fixed-size rank buckets support zero-work DP ranks during capture and replay."""
    local = scatter_rows(hidden, tp_size, tp_rank)
    weights, ids = module.gate(local)
    x = module.routed_expert_down_proj(local)
    ids = ids.int()
    if live_mask is not None:
        valid = scatter_rows(live_mask, tp_size, tp_rank)[:, None]
        weights = weights.masked_fill(~valid, 0)
        ids = ids.masked_fill(~valid, -1)
    world = dist.get_world_size(ep_group) if ep_group is not None else 1
    if world > 1:
        pad = rows_per_rank - len(local)
        if pad < 0:
            raise ValueError("EP exchange row capacity is smaller than the local shard")
        if pad:
            padding = (0, 0, 0, pad)
            x = torch.nn.functional.pad(x, padding)
            weights = torch.nn.functional.pad(weights, padding)
            ids = torch.nn.functional.pad(ids, padding, value=-1)
        send = pack_router_tokens(x, weights, ids).view(torch.uint8)
        recv = send.new_empty((world * rows_per_rank, send.size(1)))
        dist.all_gather_into_tensor(recv, send, group=ep_group)
        del send
        tokens, weights, local_ids = unpack_router_tokens(
            recv.view(x.dtype), x.size(1), ids.size(1), expert_start=expert_start,
            num_local_experts=experts.gate_up_proj.size(0))
        partial = routed_shard(tokens, weights, local_ids, experts)
        combined = x.new_empty((rows_per_rank, x.size(1)))
        dist.reduce_scatter_tensor(combined, partial, group=ep_group)
        combined = combined[:len(local)]
    else:
        combined = routed_shard(x, weights, ids - expert_start, experts)
    result = module.routed_expert_up_proj(combined) + module.shared_experts(local)
    if tp_size > 1:
        result = all_gather_rows(result, len(hidden), tp_size, tp_rank, tp_group)
    return module.combine_output_norm(result)
