"""Standalone paged CSA2 decode and verification for SM90 and SM120."""

import torch
import triton
import triton.language as tl

from .dsv41_mxfp8 import decode_ue8m0_bytes

MODULE_CONTRACT = {
    "purpose": "Score packed index keys and attend to paged and private CSA2 rows.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.triton.dsv41_mxfp8",),
}


@triton.jit
def _rows(Pool, Delta, Table, b, pos, start, width, valid,
          Q: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr,
          R: tl.constexpr, SIZE: tl.constexpr, ROWS: tl.constexpr):
    pos = pos.to(tl.int64)
    valid = valid & (pos >= 0) & (pos < start + width) & (width > 0)
    private = pos >= start
    rel = tl.minimum(tl.maximum(pos - start, 0), Q - 1)
    ptr = Delta + (b * Q + rel) * SIZE
    if ROWS > 0:
        col = tl.minimum(tl.maximum(pos // PAGE, 0), PAGES - 1)
        page = tl.load(Table + b * PAGES + col, valid & ~private, -1).to(tl.int64)
        row = page * (PAGE // R) + pos % PAGE // R
        valid = valid & (private | ((page >= 0) & (row >= 0) & (row < ROWS)))
        ptr = tl.where(private, ptr, Pool + row * SIZE)
    return ptr, valid


@triton.jit
def _fp4(code):
    mag = (code & 7).to(tl.float32)
    value = tl.where(mag < 4., mag * 0.5, tl.where(mag == 7., 6., mag - 2.))
    return tl.where((code & 8) != 0, -value, value)


# Both grids specialize this kernel. Each candidate CTA expands four block
# IDs to 32 keys. Q and K together occupy 16 KiB in BF16, with no K loop.
@triton.jit
def dsv41_paged_fp4_indexer_scores_kernel(
    Query, Coeff, Pool, Delta, Table, Starts, Widths, Positions, Blocks, Out, KeyIds,
    Q: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr, R: tl.constexpr,
    ROWS: tl.constexpr, MAX_K: tl.constexpr, C: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    b = t // Q
    width = tl.load(Widths + b).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    end = tl.load(Positions + t).to(tl.int64)
    live = tl.minimum(tl.minimum(end + 1, start + width) // R, MAX_K)
    base = tl.program_id(1) * BLOCK_K
    lane = tl.arange(0, BLOCK_K)
    dst = Out + t * MAX_K
    if C > 0:
        slot = (base + lane) // BLOCK_SIZE
        block = tl.load(Blocks + t * C + slot, slot < C, -1).to(tl.int64)
        k = block * BLOCK_SIZE + lane % BLOCK_SIZE
        active = (width > 0) & (block >= 0) & (block < tl.cdiv(MAX_K, BLOCK_SIZE)) & (k < live)
        if KeyIds is None:
            if tl.sum(active.to(tl.int32), 0) == 0:
                return
    else:
        k = (base + lane).to(tl.int64)
        if (width == 0) | (base >= live):
            tl.store(dst + k, tl.full((BLOCK_K,), -float("inf"), tl.float32), k < MAX_K)
            return
        active = k < live

    ptr, valid = _rows(Pool, Delta, Table, b, (k + 1) * R - 1, start, width,
                       active, Q, PAGES, PAGE, R, 68, ROWS)
    pair = tl.arange(0, 64)
    raw = tl.load(ptr[:, None] + pair[None, :], valid[:, None], 0)
    exp = tl.load(ptr[:, None] + 64 + pair[None, :] // 16, valid[:, None], 127)
    scale = decode_ue8m0_bytes(exp)
    even = (_fp4(raw & 15) * scale).to(tl.bfloat16)
    odd = (_fp4(raw >> 4) * scale).to(tl.bfloat16)
    h = tl.arange(0, 32)
    qp = Query + (t * 32 + h[:, None]) * 128 + 2 * pair[None, :]
    dots = tl.dot(tl.load(qp), tl.trans(even), out_dtype=tl.float32)
    dots += tl.dot(tl.load(qp + 1), tl.trans(odd), out_dtype=tl.float32)
    weight = tl.load(Coeff + t * 32 + h).to(tl.float32)
    scores = tl.sum(tl.maximum(dots, 0.) * weight[:, None], 0)
    if KeyIds is not None:
        offset = t * (C * BLOCK_SIZE) + base + lane
        tl.store(Out + offset, tl.where(valid, scores, -float("inf")), slot < C)
        tl.store(KeyIds + offset, tl.where(valid, k, MAX_K), slot < C)
    elif C > 0:
        tl.store(dst + k, scores, valid)
    else:
        tl.store(dst + k, tl.where(valid, scores, -float("inf")), k < MAX_K)


@triton.jit
def _kv(ptr, valid, OFFSET: tl.constexpr, COMPRESSED: tl.constexpr):
    p = ptr[:, None]
    mask = valid[:, None]
    if COMPRESSED:
        pair = OFFSET // 2 + tl.arange(0, 128)
        packed = tl.load(p + pair[None, :], mask, 0)
        raw = tl.load(p + 256 + pair[None, :] // 8, mask, 0)
        scale = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        even = _fp4(packed & 15) * scale
        odd = _fp4(packed >> 4) * scale
        return tl.reshape(tl.join(even, odd), (ptr.shape[0], 256)).to(tl.bfloat16)
    else:
        d = OFFSET + tl.arange(0, 256)
        raw = tl.load(p + d[None, :], mask, 0)
        data = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = decode_ue8m0_bytes(tl.load(p + 512 + d[None, :] // 32, mask, 127))
        return (data * scale).to(tl.bfloat16)


@triton.jit
def _update(q0, q1, ptr, valid, m, l, a0, a1, COMPRESSED: tl.constexpr):
    k0 = _kv(ptr, valid, 0, COMPRESSED)
    score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
    k1 = _kv(ptr, valid, 256, COMPRESSED)
    score += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
    score = tl.where(valid[None, :], score * (512 ** -0.5), -float("inf"))
    new_m = tl.maximum(m, tl.max(score, 1))
    alpha = tl.exp(m - new_m)
    p = tl.exp(score - new_m[:, None])
    new_l = l * alpha + tl.sum(p, 1)
    prob = p.to(tl.bfloat16)
    a0 = tl.dot(prob, k0, a0 * alpha[:, None], out_dtype=tl.float32)
    a1 = tl.dot(prob, k1, a1 * alpha[:, None], out_dtype=tl.float32)
    return new_m, new_l, a0, a1


# Single stage, no double buffering. BF16 operand budget per CTA:
# Q 16 KiB + shared K/V 32 KiB + P 1 KiB = 49 KiB. FP32 accumulators
# use 32 words/thread across 8 warps or 64 across 4. Layout replication, scratch
# and spills are compiler dependent, so check the compiled specialization.
@triton.jit
def dsv41_paged_csa2_attend_kernel(
    Query, Window, Current, Pool, Delta, Ids, Table, Starts, Widths, Positions, Sink, Out,
    Q: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr, R: tl.constexpr,
    WROWS: tl.constexpr, CROWS: tl.constexpr, WIN: tl.constexpr, K: tl.constexpr,
    H: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_N: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    b = t // Q
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < H
    q_offsets = (t * H + h[:, None]) * 512 + tl.arange(0, 256)[None, :]
    width = tl.load(Widths + b).to(tl.int64)
    part = tl.program_id(2)
    if SPLIT_N > 1:
        base = ((t * H + h) * SPLIT_N + part) * 516
        out_offsets = base[:, None] + tl.arange(0, 256)[None, :]
    else:
        out_offsets = q_offsets
    if width == 0:
        if SPLIT_N > 1:
            tl.store(Out + base + 512, -1.e30, h_mask)
            tl.store(Out + base + 513, 0., h_mask)
            zero = tl.zeros((BLOCK_H, 256), tl.float32)
        else:
            zero = tl.zeros((BLOCK_H, 256), tl.bfloat16)
        tl.store(Out + out_offsets, zero, h_mask[:, None])
        tl.store(Out + out_offsets + 256, zero, h_mask[:, None])
        return
    start = tl.load(Starts + b).to(tl.int64)
    end = tl.load(Positions + t).to(tl.int64)
    q0 = tl.load(Query + q_offsets, h_mask[:, None], 0.)
    q1 = tl.load(Query + q_offsets + 256, h_mask[:, None], 0.)
    m = tl.full((BLOCK_H,), -1.e30, tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    a0 = tl.zeros((BLOCK_H, 256), tl.float32)
    a1 = tl.zeros((BLOCK_H, 256), tl.float32)
    for i in range(part * BLOCK_N, WIN, SPLIT_N * BLOCK_N):
        pos = end + 1 - WIN + i + tl.arange(0, BLOCK_N)
        wp, wvalid = _rows(Window, Current, Table, b, pos, start, width, pos <= end,
                           Q, PAGES, PAGE, 1, 528, WROWS)
        if tl.sum(wvalid.to(tl.int32), 0) > 0:
            m, l, a0, a1 = _update(q0, q1, wp, wvalid, m, l, a0, a1, False)
    if K > 0:
        for j in range(part * BLOCK_N, K, SPLIT_N * BLOCK_N):
            slot = j + tl.arange(0, BLOCK_N)
            idx = tl.load(Ids + t * K + slot, slot < K, -1).to(tl.int64)
            last = (idx + 1) * R - 1
            active = (idx >= 0) & (last <= end)
            if tl.sum(active.to(tl.int32), 0) > 0:
                cp, cvalid = _rows(Pool, Delta, Table, b, last, start, width, active,
                                   Q, PAGES, PAGE, R, 288, CROWS)
                m, l, a0, a1 = _update(q0, q1, cp, cvalid, m, l, a0, a1, True)
    if SPLIT_N > 1:
        tl.store(Out + out_offsets, a0, h_mask[:, None])
        tl.store(Out + out_offsets + 256, a1, h_mask[:, None])
        tl.store(Out + base + 512, m, h_mask)
        tl.store(Out + base + 513, l, h_mask)
        return
    sink = tl.load(Sink + h, h_mask, 0.).to(tl.float32)
    denom = tl.where(l > 0., l + tl.exp(sink - m), 1.)
    tl.store(Out + out_offsets, (a0 / denom[:, None]).to(tl.bfloat16), h_mask[:, None])
    tl.store(Out + out_offsets + 256, (a1 / denom[:, None]).to(tl.bfloat16), h_mask[:, None])


@triton.jit
def dsv41_csa2_reduce_kernel(Partial, Sink, Out, H: tl.constexpr, SPLIT_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = (row * SPLIT_N + tl.arange(0, SPLIT_N)) * 516
    m = tl.load(Partial + base + 512)
    l = tl.load(Partial + base + 513)
    sink = tl.load(Sink + row % H).to(tl.float32)
    peak = tl.maximum(tl.max(m, 0), sink)
    scale = tl.exp(m - peak)
    denom = tl.sum(l * scale, 0) + tl.exp(sink - peak)
    d = tl.arange(0, 512)
    acc = tl.load(Partial + base[:, None] + d[None, :])
    result = tl.sum(acc * scale[:, None], 0)
    tl.store(Out + row * 512 + d, (result / tl.where(denom > 0., denom, 1.)).to(tl.bfloat16))


_INT = (torch.int32, torch.int64)
_REAL = (torch.bfloat16, torch.float32)


def _check(x, name, device, shape, types):
    if (not isinstance(x, torch.Tensor) or x.device != device or x.dtype not in types
            or x.shape != shape or not x.is_contiguous()):
        raise ValueError(f"expected contiguous {name} {shape} on {device} with dtype in {types}")


def _metadata(q, heads, dim, table, starts, widths, positions, page_size):
    if q.ndim != 4 or not 1 <= q.size(0) <= 128 or not 1 <= q.size(1) <= 6:
        raise ValueError("expected q with B=1..128 and Q=1..6")
    b, n = q.shape[:2]
    device = q.device
    _check(q, "q", device, (b, n, heads, dim), (torch.bfloat16,))
    if page_size != 64 or table.ndim != 2 or not table.size(1):
        raise ValueError("expected nonempty page table and page_size=64")
    _check(table, "table", device, (b, table.size(1)), _INT)
    _check(starts, "starts", device, (b,), _INT)
    _check(widths, "widths", device, (b,), _INT)
    _check(positions, "positions", device, (b, n), _INT)
    return b, n


def _pool(pool, name, device, size):
    if pool is None:
        return 0
    if pool.ndim != 2 or not pool.size(0):
        raise ValueError(f"expected nonempty 2D {name}")
    _check(pool, name, device, (pool.size(0), size), (torch.uint8,))
    return pool.size(0)


def _scores(q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
            max_k, ratio, page_size, candidate_blocks, candidate_block_size, *, compact=False):
    b, n = _metadata(q, 32, 128, table, starts, widths, positions, page_size)
    if ratio not in (1, 2) or not 0 <= max_k <= 16384 // ratio or candidate_block_size != 8:
        raise ValueError("invalid ratio, max_k or candidate_block_size")
    _check(coeff, "coeff", q.device, (b, n, 32), _REAL)
    _check(delta_keys, "delta_keys", q.device, (b, n, 68), (torch.uint8,))
    rows = _pool(indexer_pool, "indexer_pool", q.device, 68)
    c = 0
    if candidate_blocks is not None:
        c = candidate_blocks.size(-1)
        _check(candidate_blocks, "candidate_blocks", q.device, (b, n, c), _INT)
        if c > (128 if compact else 2048):
            raise ValueError("too many candidate blocks")
    if not q.is_cuda:
        raise ValueError("expected CUDA tensors")
    size = c * candidate_block_size if compact else max_k
    out = q.new_empty((b, n, size), dtype=torch.float32)
    key_ids = torch.empty_like(out, dtype=torch.int64) if compact else None
    block_k = 32
    tiles = triton.cdiv(max_k, block_k)
    if candidate_blocks is not None:
        if not compact:
            out.fill_(-torch.inf)
        tiles = triton.cdiv(c, block_k // candidate_block_size)
    if tiles and (max_k or compact):
        with torch.cuda.device(q.device):
            dsv41_paged_fp4_indexer_scores_kernel[(b * n, tiles)](
                q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
                candidate_blocks, out, key_ids, n, table.size(1), page_size, ratio, rows,
                max_k, c, block_k, candidate_block_size, num_warps=4, num_stages=2,
            )
    return (out, key_ids) if compact else out


def dsv41_paged_fp4_indexer_candidate_scores_compact(
    q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
    max_k, ratio, page_size=64, candidate_blocks=None, candidate_block_size=8,
):
    """Return candidate-order scores and global key IDs, with max_k for invalid keys."""
    if candidate_blocks is None:
        raise ValueError("candidate_blocks required")
    return _scores(q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
                   max_k, ratio, page_size, candidate_blocks, candidate_block_size, compact=True)


def dsv41_paged_fp4_indexer_candidate_scores(
    q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
    max_k, ratio, page_size=64, candidate_blocks=None, candidate_block_size=8,
):
    """Scatter scores for unique candidate block IDs into a dense FP32 result."""
    if candidate_blocks is None:
        raise ValueError("candidate_blocks required")
    return _scores(q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
                   max_k, ratio, page_size, candidate_blocks, candidate_block_size)


def dsv41_paged_fp4_indexer_scores(
    q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
    max_k, ratio, page_size=64, candidate_blocks=None, candidate_block_size=8,
):
    """Score all visible keys or only the supplied candidate blocks."""
    launch = _scores if candidate_blocks is None else dsv41_paged_fp4_indexer_candidate_scores
    return launch(q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
                  max_k, ratio, page_size, candidate_blocks, candidate_block_size)


def dsv41_paged_csa2_attend(
    q, primary_window, current_window, compressed_pool, current_compressed,
    indices, table, starts, widths, positions, attn_sink, ratio,
    sliding_window=128, page_size=64,
):
    """Attend to visible rows. Absent pools use clamped private rows as in CSA2Batch.read."""
    heads = q.size(2) if q.ndim == 4 else 0
    if heads not in (8, 16, 32, 64):
        raise ValueError("expected 8, 16, 32 or 64 heads")
    h_blocks = triton.cdiv(heads, 16)
    b, n = _metadata(q, heads, 512, table, starts, widths, positions, page_size)
    if ratio not in (0, 1, 2) or not 1 <= sliding_window <= 128:
        raise ValueError("invalid ratio or sliding_window")
    if primary_window is not None and primary_window.ndim == 4:
        _check(primary_window, "primary_window", q.device,
               (primary_window.size(0), page_size, 1, 528), (torch.uint8,))
        primary_window = primary_window.view(-1, 528)
    wrows = _pool(primary_window, "primary_window", q.device, 528)
    _check(current_window, "current_window", q.device, (b, n, 528), (torch.uint8,))
    _check(attn_sink, "attn_sink", q.device, (heads,), _REAL)
    k = crows = 0
    if ratio and indices is not None:
        k = indices.size(-1)
        _check(indices, "indices", q.device, (b, n, k), _INT)
        if k > 512:
            raise ValueError("at most 512 selected keys")
        if k:
            crows = _pool(compressed_pool, "compressed_pool", q.device, 288)
            _check(current_compressed, "current_compressed", q.device, (b, n, 288), (torch.uint8,))
    if not q.is_cuda:
        raise ValueError("expected CUDA tensors")
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        # Stripe both sources across CTAs. Merge FP32 numerators and
        # softmax statistics per head, adding the sink only once.
        splits = 1
        blocks = b * n * h_blocks
        if k > 0 and blocks == 64:
            splits = 4
        elif k > 0 and blocks < 128:
            tiles = triton.cdiv(max(k, sliding_window), 32)
            splits = min(16 if blocks <= 8 else 8, triton.next_power_of_2(triton.cdiv(128, blocks)),
                         triton.next_power_of_2(max(2, tiles)))
        partial = out if splits == 1 else q.new_empty((b * n, heads, splits, 516), dtype=torch.float32)
        dsv41_paged_csa2_attend_kernel[(b * n, h_blocks, splits)](
            q, primary_window, current_window, compressed_pool, current_compressed,
            indices, table, starts, widths, positions, attn_sink, partial,
            n, table.size(1), page_size, ratio, wrows, crows, sliding_window, k,
            heads, 16, 32, splits, num_warps=4 if splits >= 4 else 8, num_stages=1,
        )
        if splits > 1:
            dsv41_csa2_reduce_kernel[(b * n * heads,)](partial, attn_sink, out, heads, splits)
    return out
