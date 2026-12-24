"""Grouped routed expert execution on the local latent-width expert shard."""
import torch
import torch.distributed as dist

from batchgen_kernels.ue8m0 import uses_ue8m0

from ..hy_v4.fused_ops import pack_router_tokens, unpack_router_tokens
from ..hy_v4.moe_tp_reshard import all_gather_rows, scatter_rows


# Same maximum input rows as the BF16 grouped backend. EP all-gather can
# expose a whole node's token rows to one rank before expert selection.
EXPERT_CHUNK_ROWS = 4096
# Use DeepGEMM masked 3-D grouped FP8 GEMM up to this many global tokens so
# decode steps (including 128 seqs/rank × DP8 = 1024) skip inactive experts in
# hardware without 128-row contiguous padding blowup.
MASKED_FP8_MAX_TOKENS = 1024
_SHARED_AUX_RESOURCES: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]] = {}


def _get_shared_aux_resources(device: torch.device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SHARED_AUX_RESOURCES:
        with torch.cuda.device(index):
            _SHARED_AUX_RESOURCES[index] = (
                torch.cuda.Stream(device=index),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
    return _SHARED_AUX_RESOURCES[index]


def _combine_compact(values, positions, weights, out):
    import triton
    from batchgen_kernels.triton.fused_moe_bf16 import _compact_weighted_sum_kernel

    m, h = out.shape
    _compact_weighted_sum_kernel[(m, triton.cdiv(h, 512))](
        values, positions, weights.float().contiguous(), out, m,
        H=h, TOP_K=weights.shape[1], BLOCK_H=512,
        shared_ptr=out, shared_stride=h,
        SHARED_OFFSET=0, SHARED_ROWS=0, SHARED_GROUP_ROWS=1,
        SHARED_GROUP_STRIDE=1, ROW_ORIGIN=0, HAS_SHARED=False,
        COMPACT=True, num_warps=4,
    )
    return out


def _resolve_masked_gemm(deep_gemm):
    for name in (
        "fp8_m_grouped_gemm_nt_masked",
        "m_grouped_fp8_gemm_nt_masked",
        "m_grouped_gemm_fp8_fp8_bf16_nt_masked",
    ):
        fn = getattr(deep_gemm, name, None)
        if callable(fn):
            return fn
    raise RuntimeError("HY4 Flash masked FP8 MoE requires deep_gemm.fp8_m_grouped_gemm_nt_masked")


def _grouped_fp8_masked(x, weights, ids, experts):
    import deep_gemm
    import triton
    from batchgen_kernels.triton.hy4_flash import (
        fp8_masked_clamped_swiglu_quant_kernel,
        fp8_masked_gather_quant_kernel,
        fp8_masked_route_kernel,
    )

    if uses_ue8m0(x.device):
        raise RuntimeError(
            "HY4 Flash masked FP8 MoE quant kernels emit FP32 scales and cannot run on UE8M0 devices; "
            "route Blackwell FP8 MoE through _grouped_fp8_contiguous"
        )
    masked_gemm = _resolve_masked_gemm(deep_gemm)
    w13, w2 = experts.gate_up_proj, experts.down_proj
    e_local, h, n = w2.shape
    m, topk = ids.shape
    if h % 128 or n % 128:
        raise ValueError(f"HY4 Flash masked FP8 requires 128-aligned dims, got H={h}, N={n}")
    max_m = max(64, ((m + 63) // 64) * 64)
    masked_m = torch.zeros((e_local,), dtype=torch.int32, device=x.device)
    positions = torch.empty((m, topk), dtype=torch.int32, device=x.device)
    sources = torch.empty((e_local * max_m,), dtype=torch.int32, device=x.device)
    slots = ids.numel()
    fp8_masked_route_kernel[(triton.cdiv(slots, 128),)](
        ids.contiguous(), masked_m, positions, sources, slots,
        EXPERTS=e_local, TOPK=topk, MAX_M=max_m, TILE=128,
    )
    rows_per_launch = min(32, max_m)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    fp8_min = float(torch.finfo(torch.float8_e4m3fn).min)
    x_fp8 = torch.empty((e_local, max_m, h), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale_mn = torch.empty((e_local, h // 128, max_m), dtype=torch.float32, device=x.device)
    x_c = x.contiguous()
    fp8_masked_gather_quant_kernel[(h // 128, rows_per_launch, e_local)](
        x_c, sources, masked_m, x_fp8, x_scale_mn,
        x_c.stride(0), H=h, MAX_M=max_m, NUM_GROUPS=h // 128,
        FP8_MAX=fp8_max, FP8_MIN=fp8_min, BLOCK_K=128, num_warps=4,
    )
    pair = torch.empty((e_local, max_m, 2 * n), dtype=torch.bfloat16, device=x.device)
    expected_m = max(1, (m * topk + e_local * 8) // (e_local * 8))
    masked_gemm(
        (x_fp8, x_scale_mn.transpose(1, 2)),
        (w13, experts.gate_up_proj_scale_inv),
        pair, masked_m, expected_m, disable_ue8m0_cast=True,
    )
    del x_fp8, x_scale_mn, sources
    act_fp8 = torch.empty((e_local, max_m, n), dtype=torch.float8_e4m3fn, device=x.device)
    act_scale_mn = torch.empty((e_local, n // 128, max_m), dtype=torch.float32, device=x.device)
    fp8_masked_clamped_swiglu_quant_kernel[(n // 128, rows_per_launch, e_local)](
        pair, masked_m, act_fp8, act_scale_mn,
        N=n, MAX_M=max_m, NUM_GROUPS=n // 128, LIMIT=10.0,
        FP8_MAX=fp8_max, FP8_MIN=fp8_min, BLOCK_K=128, num_warps=4,
    )
    del pair
    values = torch.empty((e_local, max_m, h), dtype=torch.bfloat16, device=x.device)
    masked_gemm(
        (act_fp8, act_scale_mn.transpose(1, 2)),
        (w2, experts.down_proj_scale_inv),
        values, masked_m, expected_m, disable_ue8m0_cast=True,
    )
    del act_fp8, act_scale_mn
    out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    return _combine_compact(values.view(e_local * max_m, h), positions, weights, out)


def _grouped_fp8_contiguous(x, weights, ids, experts):
    import deep_gemm
    import triton
    from batchgen.ops.moe.grouped_fp8_deepgemm_moe import deepgemm_m_alignment
    from batchgen.ops.quantization.act_quant import act_quant
    from batchgen_kernels.triton.hy4_flash import (
        fp8_contig_clamped_swiglu_kernel,
        fp8_contig_count_kernel,
        fp8_contig_gather_kernel,
        fp8_contig_offsets_kernel,
        fp8_contig_route_kernel,
    )

    w13, w2 = experts.gate_up_proj, experts.down_proj
    align = deepgemm_m_alignment()
    if align != 128:
        raise ValueError(f"HY4 Flash planned grouped FP8 M alignment 128, got {align}")
    e_local, h, n = w2.shape
    m, topk = ids.shape
    slots = ids.numel()
    active = min(slots, e_local)
    rows = max(align, ((slots + active * (align - 1)) // align) * align)
    counts = torch.zeros((e_local,), dtype=torch.int32, device=x.device)
    cursor = torch.empty((e_local,), dtype=torch.int32, device=x.device)
    positions = torch.empty((m, topk), dtype=torch.int32, device=x.device)
    layout = torch.full((rows,), -1, dtype=torch.int32, device=x.device)
    sources = torch.empty((rows,), dtype=torch.int32, device=x.device)
    grid = (triton.cdiv(slots, 128),)
    ids_c = ids.contiguous()
    fp8_contig_count_kernel[grid](ids_c, counts, slots, EXPERTS=e_local, TILE=128)
    fp8_contig_offsets_kernel[(1,)](counts, cursor, EXPERTS=e_local, ALIGN=align,
                                    BLOCK=max(2, triton.next_power_of_2(e_local)))
    fp8_contig_route_kernel[grid](ids_c, cursor, positions, layout, sources, slots,
                                  EXPERTS=e_local, TOPK=topk, TILE=128)
    x_c = x.contiguous()
    gathered = torch.empty((rows, h), dtype=x.dtype, device=x.device)
    fp8_contig_gather_kernel[(rows, triton.cdiv(h, 256))](
        x_c, sources, layout, gathered, x_c.stride(0), H=h, BLOCK=256,
    )
    gemm = deep_gemm.m_grouped_fp8_gemm_nt_contiguous
    aq = act_quant(gathered, block_size=align, scale_tma_aligned=True)
    del gathered, sources
    pair = torch.empty((rows, 2 * n), dtype=x.dtype, device=x.device)
    gemm(aq, (w13, experts.gate_up_proj_scale_inv), pair, layout)
    del aq
    act = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    fp8_contig_clamped_swiglu_kernel[(rows, triton.cdiv(n, 256))](
        pair, layout, act, N=n, LIMIT=10.0, BLOCK=256,
    )
    del pair
    hq = act_quant(act, block_size=align, scale_tma_aligned=True)
    del act
    values = torch.empty((rows, h), dtype=x.dtype, device=x.device)
    gemm(hq, (w2, experts.down_proj_scale_inv), values, layout)
    del hq
    out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    return _combine_compact(values, positions, weights, out)


def _grouped_fp8(x, weights, ids, experts):
    if not len(x):
        return x.new_empty((0, x.size(1)))
    w2 = experts.down_proj
    if (w2.dtype != torch.float8_e4m3fn or experts.gate_up_proj_scale_inv.dtype != torch.float32
            or experts.down_proj_scale_inv.dtype != torch.float32):
        raise ValueError("Grouped Flash experts require E4M3 matrices and FP32 runtime scales")
    if x.is_cuda and len(x) <= MASKED_FP8_MAX_TOKENS and not uses_ue8m0(x.device):
        return _grouped_fp8_masked(x, weights, ids, experts)
    return _grouped_fp8_contiguous(x, weights, ids, experts)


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
    world = dist.get_world_size(ep_group) if ep_group is not None else 1
    overlap_shared = world > 1 and local.is_cuda and len(local) > 0
    if overlap_shared:
        aux_stream, ev_fork, ev_join = _get_shared_aux_resources(local.device)
        ms = torch.cuda.current_stream(local.device)
        ev_fork.record(ms)
        with torch.cuda.stream(aux_stream):
            aux_stream.wait_event(ev_fork)
            shared = module.shared_experts(local)
            ev_join.record(aux_stream)
    weights, ids = module.gate(local)
    x = module.routed_expert_down_proj(local)
    ids = ids.int()
    if live_mask is not None:
        valid = scatter_rows(live_mask, tp_size, tp_rank)[:, None]
        weights = weights.masked_fill(~valid, 0)
        ids = ids.masked_fill(~valid, -1)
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
        x_dtype, x_width, x_device, local_topk = x.dtype, x.size(1), x.device, ids.size(1)
        del x, weights, ids
        recv = send.new_empty((world * rows_per_rank, send.size(1)))
        dist.all_gather_into_tensor(recv, send, group=ep_group)
        del send
        tokens, weights, local_ids = unpack_router_tokens(
            recv.view(x_dtype), x_width, local_topk, expert_start=expert_start,
            num_local_experts=experts.gate_up_proj.size(0))
        del recv
        partial = routed_shard(tokens, weights, local_ids, experts)
        del tokens, weights, local_ids
        combined = torch.empty((rows_per_rank, x_width), dtype=x_dtype, device=x_device)
        dist.reduce_scatter_tensor(combined, partial, group=ep_group)
        del partial
        combined = combined[:len(local)]
    else:
        combined = routed_shard(x, weights, ids - expert_start, experts)
    routed = module.routed_expert_up_proj(combined)
    if overlap_shared:
        ms.wait_event(ev_join)
        result = routed + shared
    else:
        result = routed + module.shared_experts(local)
    if tp_size > 1:
        result = all_gather_rows(result, len(hidden), tp_size, tp_rank, tp_group)
    return module.combine_output_norm(result)
