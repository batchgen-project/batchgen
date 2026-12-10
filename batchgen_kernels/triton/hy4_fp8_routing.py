"""Fixed-shape expert dispatch for block-FP8 grouped GEMMs."""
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
