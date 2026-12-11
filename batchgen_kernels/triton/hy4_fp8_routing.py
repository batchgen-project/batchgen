"""Fixed-shape expert dispatch for block-FP8 grouped GEMMs."""
import torch
import triton
import triton.language as tl

from .fused_moe_bf16 import _compact_weighted_sum_kernel


@triton.jit
def _count(ids, counts, slots, EXPERTS: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    expert = tl.load(ids + idx, idx < slots, -1)
    tl.atomic_add(counts + expert, 1, mask=(expert >= 0) & (expert < EXPERTS), sem="relaxed")


@triton.jit
def _offsets(counts, cursor, experts: tl.constexpr, ALIGN: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    count = tl.load(counts + idx, idx < experts, 0)
    length = tl.cdiv(count, ALIGN) * ALIGN
    tl.store(cursor + idx, tl.cumsum(length) - length, idx < experts)


@triton.jit
def _route(ids, cursor, positions, layout, sources, slots, EXPERTS: tl.constexpr, TOPK: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    expert = tl.load(ids + idx, idx < slots, -1)
    live = (expert >= 0) & (expert < EXPERTS)
    row = tl.atomic_add(cursor + expert, 1, mask=live, sem="relaxed")
    tl.store(positions + idx, tl.where(live, row, -1), idx < slots)
    tl.store(layout + row, expert, live)
    tl.store(sources + row, idx // TOPK, live)


@triton.jit
def _gather(x, sources, layout, result, stride_x, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(layout + row) >= 0
    src = tl.load(sources + row)
    value = tl.load(x + src.to(tl.int64) * stride_x + col, live & (col < H), 0.)
    tl.store(result + row.to(tl.int64) * H + col, value, col < H)


@triton.jit
def _activate(pair, output, N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.minimum(tl.load(pair + row * (2 * N) + col, col < N, 0.).to(tl.float32), LIMIT)
    up = tl.load(pair + row * (2 * N) + N + col, col < N, 0.).to(tl.float32)
    up = tl.maximum(-LIMIT, tl.minimum(up, LIMIT))
    tl.store(output + row * N + col, gate * tl.sigmoid(gate) * up, col < N)


def dispatch(x, ids, buffers, alignment):
    counts, cursor = buffers["counts"], buffers["cursor"]
    layout, positions, sources = buffers["layout"], buffers["positions"], buffers["sources"]
    layout.fill_(-1)
    counts.zero_()
    slots = ids.numel()
    grid = (triton.cdiv(slots, 128),)
    _count[grid](ids, counts, slots, counts.numel(), 128)
    _offsets[(1,)](counts, cursor, counts.numel(), alignment,
                    triton.next_power_of_2(counts.numel()))
    _route[grid](ids, cursor, positions, layout, sources, slots, counts.numel(), ids.shape[1], 128)
    _gather[(layout.numel(), triton.cdiv(x.shape[1], 256))](
        x, sources, layout, buffers["input"], x.stride(0), x.shape[1], 256)


def activate(pair, output, limit):
    rows, n = output.shape
    _activate[(rows, triton.cdiv(n, 256))](pair, output, n, limit, 256)


def combine(values, positions, weights, out, shared, offset, group_rows, stride, origin):
    m, h = out.shape
    _compact_weighted_sum_kernel[(m, triton.cdiv(h, 512))](
        values, positions, weights, out, m, H=h, TOP_K=weights.shape[1], BLOCK_H=512,
        shared_ptr=out if shared is None else shared,
        shared_stride=h if shared is None else shared.stride(0),
        SHARED_OFFSET=offset, SHARED_ROWS=0 if shared is None else shared.shape[0],
        SHARED_GROUP_ROWS=group_rows, SHARED_GROUP_STRIDE=stride, ROW_ORIGIN=origin,
        HAS_SHARED=shared is not None, COMPACT=True, num_warps=4)


@triton.jit
def _masked_route_kernel(IDS, MASKED_M, POSITIONS, SOURCES, SLOTS,
                         EXPERTS: tl.constexpr, TOPK: tl.constexpr,
                         MAX_M: tl.constexpr, TILE: tl.constexpr):
    """Assign each local (token, slot) to (expert, local_row) for masked DeepGEMM."""
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = idx < SLOTS
    e = tl.load(IDS + idx, mask=mask, other=-1)
    live = mask & (e >= 0) & (e < EXPERTS)
    row = tl.atomic_add(MASKED_M + e, 1, mask=live, sem="relaxed")
    in_bounds = live & (row < MAX_M)
    flat = e * MAX_M + row
    tl.store(POSITIONS + idx, tl.where(in_bounds, flat, -1), mask=mask)
    tl.store(SOURCES + flat, idx // TOPK, mask=in_bounds)


@triton.jit
def _masked_gather_quant_kernel(X, SOURCES, MASKED_M, OUT_FP8, OUT_SCALE,
                                STRIDE_XM, H: tl.constexpr, MAX_M: tl.constexpr,
                                NUM_GROUPS: tl.constexpr,
                                FP8_MAX: tl.constexpr, FP8_MIN: tl.constexpr,
                                BLOCK_K: tl.constexpr):
    """Gather BF16 tokens and quantize to FP8 + MN-major scales for live rows only."""
    g = tl.program_id(0)
    row_blk = tl.program_id(1)
    e = tl.program_id(2)
    row_step = tl.num_programs(1)
    live_rows = tl.minimum(tl.load(MASKED_M + e), MAX_M)
    offs_k = g * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < H
    src_base = SOURCES + e.to(tl.int64) * MAX_M
    out_base = OUT_FP8 + e.to(tl.int64) * MAX_M * H + offs_k
    # MN-major scale layout: [E, NUM_GROUPS, MAX_M] contiguous -> transposed [E, MAX_M, NUM_GROUPS]
    scale_base = OUT_SCALE + (e.to(tl.int64) * NUM_GROUPS + g) * MAX_M
    for r in tl.range(row_blk, live_rows, row_step):
        tok = tl.load(src_base + r).to(tl.int64)
        val = tl.load(X + tok * STRIDE_XM + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(val), axis=0), 1e-10)
        scale = amax / FP8_MAX
        q = tl.clamp(val / scale, FP8_MIN, FP8_MAX).to(OUT_FP8.dtype.element_ty)
        tl.store(out_base + r.to(tl.int64) * H, q, mask=k_mask)
        tl.store(scale_base + r, scale)


@triton.jit
def _masked_clamped_swiglu_quant_kernel(PAIR, MASKED_M, OUT_FP8, OUT_SCALE,
                                        N: tl.constexpr, MAX_M: tl.constexpr,
                                        NUM_GROUPS: tl.constexpr,
                                        LIMIT: tl.constexpr,
                                        FP8_MAX: tl.constexpr, FP8_MIN: tl.constexpr,
                                        BLOCK_K: tl.constexpr):
    """Fused clamped SwiGLU (limit=10) + 128-group FP8 quant over live rows only."""
    g = tl.program_id(0)
    row_blk = tl.program_id(1)
    e = tl.program_id(2)
    row_step = tl.num_programs(1)
    live_rows = tl.minimum(tl.load(MASKED_M + e), MAX_M)
    offs_k = g * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < N
    pair_base = PAIR + e.to(tl.int64) * MAX_M * (2 * N) + offs_k
    out_base = OUT_FP8 + e.to(tl.int64) * MAX_M * N + offs_k
    scale_base = OUT_SCALE + (e.to(tl.int64) * NUM_GROUPS + g) * MAX_M
    for r in tl.range(row_blk, live_rows, row_step):
        row_off = r.to(tl.int64) * (2 * N)
        gate = tl.load(pair_base + row_off, mask=k_mask, other=0.0).to(tl.float32)
        up = tl.load(pair_base + row_off + N, mask=k_mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, LIMIT)
        up = tl.maximum(-LIMIT, tl.minimum(up, LIMIT))
        act = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(act), axis=0), 1e-10)
        scale = amax / FP8_MAX
        q = tl.clamp(act / scale, FP8_MIN, FP8_MAX).to(OUT_FP8.dtype.element_ty)
        tl.store(out_base + r.to(tl.int64) * N, q, mask=k_mask)
        tl.store(scale_base + r, scale)


def masked_route(ids, masked_m, positions, sources, max_m):
    masked_m.zero_()
    slots = ids.numel()
    if slots == 0:
        return
    _masked_route_kernel[(triton.cdiv(slots, 128),)](
        ids, masked_m, positions, sources, slots,
        EXPERTS=masked_m.numel(), TOPK=ids.shape[1], MAX_M=max_m, TILE=128,
    )
    masked_m.clamp_(max=max_m)


def masked_gather_quant(x, sources, masked_m, out_fp8, out_scale_mn, block_k=128):
    experts, max_m, h = out_fp8.shape
    if h % block_k != 0:
        raise ValueError(f"masked_gather_quant requires H ({h}) divisible by block_k ({block_k})")
    num_groups = h // block_k
    rows_per_launch = min(32, max_m)
    finfo = torch.finfo(out_fp8.dtype)
    _masked_gather_quant_kernel[(num_groups, rows_per_launch, experts)](
        x, sources, masked_m, out_fp8, out_scale_mn,
        x.stride(0), H=h, MAX_M=max_m, NUM_GROUPS=num_groups,
        FP8_MAX=float(finfo.max), FP8_MIN=float(finfo.min),
        BLOCK_K=block_k, num_warps=4,
    )


def masked_clamped_swiglu_quant(pair, masked_m, out_fp8, out_scale_mn, limit, block_k=128):
    experts, max_m, n = out_fp8.shape
    if n % block_k != 0:
        raise ValueError(f"masked_clamped_swiglu_quant requires N ({n}) divisible by block_k ({block_k})")
    num_groups = n // block_k
    rows_per_launch = min(32, max_m)
    finfo = torch.finfo(out_fp8.dtype)
    _masked_clamped_swiglu_quant_kernel[(num_groups, rows_per_launch, experts)](
        pair, masked_m, out_fp8, out_scale_mn,
        N=n, MAX_M=max_m, NUM_GROUPS=num_groups, LIMIT=float(limit),
        FP8_MAX=float(finfo.max), FP8_MIN=float(finfo.min),
        BLOCK_K=block_k, num_warps=4,
    )
