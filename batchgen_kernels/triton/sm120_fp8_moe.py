"""SM120 grouped E4M3 experts. All routing metadata stays on the GPU."""
import math

import torch
import triton
import triton.language as tl

from .fused_moe_bf16 import _compact_weighted_sum_kernel
from .hy4_flash import (
    fp8_contig_count_kernel,
    fp8_contig_offsets_kernel,
    fp8_contig_route_kernel,
)
from .sm120_fp8_gemm import _block_nt, per_token_group128_fp8_quant

_MASKED_SMALL_TOKENS = 256
_MASKED_MAX_TOKENS = 1024
_PREFILL_CHUNK_TOKENS = 4096
_DECODE_SMALL_TILE = 16
_DECODE_LARGE_TILE = 32
_PREFILL_TILE = 64


@triton.jit
def _fp8_gather_kernel(
    Q_IN, S_IN, SOURCES, LAYOUT, Q_OUT, S_OUT,
    H: tl.constexpr, GROUPS: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile_start = (row // TILE) * TILE
    if tl.load(LAYOUT + tile_start) < 0:
        return
    expert = tl.load(LAYOUT + row)
    c = tl.arange(0, 128)
    if expert >= 0:
        src = tl.load(SOURCES + row).to(tl.int64)
        for g in tl.static_range(GROUPS):
            val = tl.load(Q_IN + src * H + g * 128 + c)
            sc = tl.load(S_IN + src * GROUPS + g)
            tl.store(Q_OUT + row * H + g * 128 + c, val)
            tl.store(S_OUT + row * GROUPS + g, sc)
    else:
        zeros = tl.zeros((128,), dtype=Q_OUT.dtype.element_ty)
        for g in tl.static_range(GROUPS):
            tl.store(Q_OUT + row * H + g * 128 + c, zeros)
            tl.store(S_OUT + row * GROUPS + g, 0.0)


@triton.jit
def _clamped_swiglu_fp8_quant_kernel(
    PAIR, LAYOUT, Q_OUT, S_OUT,
    N: tl.constexpr, GROUPS: tl.constexpr, LIMIT: tl.constexpr, HAS_LIMIT: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile_start = (row // TILE) * TILE
    if tl.load(LAYOUT + tile_start) < 0:
        return
    expert = tl.load(LAYOUT + row)
    c = tl.arange(0, 128)
    if expert >= 0:
        row_pair = PAIR + row * (2 * N)
        for g in tl.static_range(GROUPS):
            base = row_pair + g * 128 + c
            gate = tl.load(base).to(tl.float32)
            up = tl.load(base + N).to(tl.float32)
            if HAS_LIMIT:
                gate = tl.minimum(gate, LIMIT)
                up = tl.clamp(up, -LIMIT, LIMIT)
            act = gate * tl.sigmoid(gate) * up
            scale = tl.maximum(tl.max(tl.abs(act), axis=0), 1e-10) / 448.0
            tl.store(S_OUT + row * GROUPS + g, scale)
            tl.store(
                Q_OUT + row * N + g * 128 + c,
                tl.clamp(act / scale, -448.0, 448.0).to(Q_OUT.dtype.element_ty),
            )
    else:
        zeros = tl.zeros((128,), dtype=Q_OUT.dtype.element_ty)
        for g in tl.static_range(GROUPS):
            tl.store(Q_OUT + row * N + g * 128 + c, zeros)
            tl.store(S_OUT + row * GROUPS + g, 0.0)


def sm120_fp8_grouped_gemm_masked(x_fp8, x_scale, w_fp8, w_scale_inv, layout, *, tile=_DECODE_SMALL_TILE):
    """Decode with 16- or 32-row expert tiles. Rows marked -1 are never consumed."""
    k = x_fp8.size(1)
    if tile == _DECODE_SMALL_TILE and k >= 3072:
        bn, nw = 128, 4
    elif k < 3072:
        bn, nw = 64, 8
    else:
        bn, nw = 64, 4
    return _block_nt(
        x_fp8, x_scale, w_fp8, w_scale_inv, layout,
        bm=tile, bn=bn, masked=True, num_warps=nw, num_stages=3,
    )


def sm120_fp8_grouped_gemm_contiguous(x_fp8, x_scale, w_fp8, w_scale_inv, layout):
    """Prefill with 64-row expert tiles and zero-padded activations."""
    return _block_nt(
        x_fp8, x_scale, w_fp8, w_scale_inv, layout,
        bm=_PREFILL_TILE, bn=64, num_warps=4, num_stages=3,
    )


def _route_fp8(q_in, s_in, ids, experts, tile):
    m, topk = ids.shape
    h = q_in.size(1)
    groups = h // 128
    slots = ids.numel()
    # At most tile-1 padding rows per active expert. The total is a tile multiple.
    rows = (slots + min(slots, experts) * (tile - 1)) // tile * tile
    counts = ids.new_zeros(experts, dtype=torch.int32)
    cursor = torch.empty_like(counts)
    positions = ids.new_empty((m, topk), dtype=torch.int32)
    layout = ids.new_full((rows,), -1, dtype=torch.int32)
    sources = torch.empty_like(layout)
    grid = (triton.cdiv(slots, 128),)
    ids = ids.contiguous()
    fp8_contig_count_kernel[grid](ids, counts, slots, EXPERTS=experts, TILE=128)
    fp8_contig_offsets_kernel[(1,)](counts, cursor, EXPERTS=experts, ALIGN=tile,
                                    BLOCK=max(2, triton.next_power_of_2(experts)))
    fp8_contig_route_kernel[grid](ids, cursor, positions, layout, sources, slots,
                                  EXPERTS=experts, TOPK=topk, TILE=128)
    q_gathered = q_in.new_empty((rows, h))
    s_gathered = s_in.new_empty((rows, groups))
    _fp8_gather_kernel[(rows,)](
        q_in, s_in, sources, layout, q_gathered, s_gathered,
        H=h, GROUPS=groups, TILE=tile, num_warps=2,
    )
    return q_gathered, s_gathered, positions, layout


def _run_chunk(x, weights, local_ids, experts, masked, tile, swiglu_limit: float | None = 10.0):
    w13, w2 = experts.gate_up_proj, experts.down_proj
    e, h, n = w2.shape
    m, topk = local_ids.shape
    # Quantize input tokens once before gather to halve gather HBM traffic.
    q_in, s_in = per_token_group128_fp8_quant(x.contiguous())
    q, scales, positions, layout = _route_fp8(q_in, s_in, local_ids, e, tile)
    del q_in, s_in
    if masked:
        pair = sm120_fp8_grouped_gemm_masked(
            q, scales, w13, experts.gate_up_proj_scale_inv, layout, tile=tile,
        )
    else:
        pair = sm120_fp8_grouped_gemm_contiguous(
            q, scales, w13, experts.gate_up_proj_scale_inv, layout,
        )
    del q, scales
    rows = len(layout)
    n_groups = n // 128
    q_act = w13.new_empty((rows, n))
    s_act = x.new_empty((rows, n_groups), dtype=torch.float32)
    _clamped_swiglu_fp8_quant_kernel[(rows,)](
        pair, layout, q_act, s_act,
        N=n, GROUPS=n_groups, LIMIT=swiglu_limit, HAS_LIMIT=swiglu_limit is not None,
        TILE=tile, num_warps=2,
    )
    del pair
    if masked:
        values = sm120_fp8_grouped_gemm_masked(
            q_act, s_act, w2, experts.down_proj_scale_inv, layout, tile=tile,
        )
    else:
        values = sm120_fp8_grouped_gemm_contiguous(
            q_act, s_act, w2, experts.down_proj_scale_inv, layout,
        )
    del q_act, s_act
    out = x.new_empty((m, h))
    _compact_weighted_sum_kernel[(m, triton.cdiv(h, 512))](
        values, positions, weights.float().contiguous(), out, m,
        H=h, TOP_K=topk, BLOCK_H=512, shared_ptr=out, shared_stride=h,
        SHARED_OFFSET=0, SHARED_ROWS=0, SHARED_GROUP_ROWS=1,
        SHARED_GROUP_STRIDE=1, ROW_ORIGIN=0, HAS_SHARED=False,
        COMPACT=True, num_warps=4,
    )
    return out


def sm120_grouped_fp8_moe(x, weights, local_ids, experts, swiglu_limit: float | None = 10.0):
    """Ignore non-local slots and reduce the down projection with FP32 route weights."""
    if swiglu_limit is not None:
        if (type(swiglu_limit) not in (int, float) or not math.isfinite(swiglu_limit)
                or swiglu_limit <= 0):
            raise ValueError("swiglu_limit must be None or a finite positive number")
        swiglu_limit = float(swiglu_limit)
    w13, w2 = experts.gate_up_proj, experts.down_proj
    e, h, n = w2.shape
    if (not e or not h or not n or h % 128 or n % 128 or w13.shape != (e, 2 * n, h)
            or x.shape != (len(local_ids), h) or x.dtype != torch.bfloat16):
        raise ValueError("Expected BF16 [M,H] and 128-aligned experts [E,2N,H], [E,H,N]")
    if (local_ids.ndim != 2 or local_ids.dtype not in (torch.int32, torch.int64)
            or weights.shape != local_ids.shape or weights.device != x.device
            or local_ids.device != x.device):
        raise ValueError("Expected matching [M,topk] weights and integer expert IDs on the input device")
    if not local_ids.numel():
        return torch.zeros_like(x)
    m = local_ids.shape[0]
    if m <= _MASKED_SMALL_TOKENS:
        return _run_chunk(x, weights, local_ids, experts, True, _DECODE_SMALL_TILE, swiglu_limit)
    if m <= _MASKED_MAX_TOKENS:
        return _run_chunk(x, weights, local_ids, experts, True, _DECODE_LARGE_TILE, swiglu_limit)
    if m <= _PREFILL_CHUNK_TOKENS:
        return _run_chunk(x, weights, local_ids, experts, False, _PREFILL_TILE, swiglu_limit)
    out = x.new_empty((m, h))
    for start in range(0, m, _PREFILL_CHUNK_TOKENS):
        stop = min(start + _PREFILL_CHUNK_TOKENS, m)
        out[start:stop] = _run_chunk(
            x[start:stop], weights[start:stop], local_ids[start:stop],
            experts, False, _PREFILL_TILE, swiglu_limit,
        )
    return out
