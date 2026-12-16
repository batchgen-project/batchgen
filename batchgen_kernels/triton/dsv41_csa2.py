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
    m = (code & 7).to(tl.int32)
    normal = ((m + 252) << 22).to(tl.float32, bitcast=True)
    value = tl.where(m < 2, m.to(tl.float32) * 0.5, normal)
    sign = (code & 8).to(tl.int32) << 28
    return (value.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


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
        active = (width > 0) & (block >= 0) & (block < ((MAX_K + BLOCK_SIZE - 1) // BLOCK_SIZE)) & (k < live)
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
        even = _fp4(packed & 15)
        odd = _fp4(packed >> 4)
    else:
        d = OFFSET + 2 * tl.arange(0, 128)
        raw = tl.load(p + d[None, :], mask, 0)
        even = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        raw_odd = tl.load(p + d[None, :] + 1, mask, 0)
        odd = raw_odd.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = decode_ue8m0_bytes(tl.load(p + 512 + d[None, :] // 32, mask, 127))
    return (even * scale).to(tl.bfloat16), (odd * scale).to(tl.bfloat16)


@triton.jit
def _update(q0e, q0o, q1e, q1o, ptr, valid, m, l, a0e, a0o, a1e, a1o, COMPRESSED: tl.constexpr):
    k0e, k0o = _kv(ptr, valid, 0, COMPRESSED)
    score = tl.dot(q0e, tl.trans(k0e), out_dtype=tl.float32)
    score += tl.dot(q0o, tl.trans(k0o), out_dtype=tl.float32)
    k1e, k1o = _kv(ptr, valid, 256, COMPRESSED)
    score += tl.dot(q1e, tl.trans(k1e), out_dtype=tl.float32)
    score += tl.dot(q1o, tl.trans(k1o), out_dtype=tl.float32)
    score = tl.where(valid[None, :], score * (512 ** -0.5), -float("inf"))
    new_m = tl.maximum(m, tl.max(score, 1))
    alpha = tl.exp(m - new_m)
    p = tl.exp(score - new_m[:, None])
    new_l = l * alpha + tl.sum(p, 1)
    prob = p.to(tl.bfloat16)
    a0e = tl.dot(prob, k0e, a0e * alpha[:, None], out_dtype=tl.float32)
    a0o = tl.dot(prob, k0o, a0o * alpha[:, None], out_dtype=tl.float32)
    a1e = tl.dot(prob, k1e, a1e * alpha[:, None], out_dtype=tl.float32)
    a1o = tl.dot(prob, k1o, a1o * alpha[:, None], out_dtype=tl.float32)
    return new_m, new_l, a0e, a0o, a1e, a1o


# Single stage, no double buffering. At BLOCK_N=16 the BF16 operands
# are Q 16 KiB + shared K/V 16 KiB + P 512 B. FP32 accumulators
# use 32 words/thread across 8 warps or 64 across 4. Layout replication, scratch
# and spills are compiler dependent, so check the compiled specialization.
@triton.jit
def dsv41_paged_csa2_attend_kernel(
    Query, Window, Current, Pool, Delta, Ids, Table, Starts, Widths, Positions, Sink, Out,
    Q: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr, R: tl.constexpr,
    WROWS: tl.constexpr, CROWS: tl.constexpr, WIN: tl.constexpr, K: tl.constexpr,
    H: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_N: tl.constexpr,
):
    # Query and partial offsets fit int32 (at most 128*6*64*16*516
    # elements). Keep page-table addressing and KV positions in int64.
    t = tl.program_id(0)
    b = (t // Q).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < H
    width = tl.load(Widths + b).to(tl.int64)
    part = tl.program_id(2)
    if width == 0:
        if SPLIT_N > 1:
            base = ((t * H + h) * SPLIT_N + part) * 516
            tl.store(Out + base + 512, -1.e30, h_mask)
            tl.store(Out + base + 513, 0., h_mask)
            zero = tl.zeros((BLOCK_H, 256), tl.float32)
        else:
            base = (t * H + h) * 512
            zero = tl.zeros((BLOCK_H, 256), tl.bfloat16)
        out_offsets = base[:, None] + tl.arange(0, 256)[None, :]
        tl.store(Out + out_offsets, zero, h_mask[:, None])
        tl.store(Out + out_offsets + 256, zero, h_mask[:, None])
        return
    start = tl.load(Starts + b).to(tl.int64)
    end = tl.load(Positions + t).to(tl.int64)
    qp = Query + (t * H + h[:, None]) * 512 + 2 * tl.arange(0, 128)[None, :]
    q0e = tl.load(qp, h_mask[:, None], 0.)
    q0o = tl.load(qp + 1, h_mask[:, None], 0.)
    q1e = tl.load(qp + 256, h_mask[:, None], 0.)
    q1o = tl.load(qp + 257, h_mask[:, None], 0.)
    m = tl.full((BLOCK_H,), -1.e30, tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    a0e = tl.zeros((BLOCK_H, 128), tl.float32)
    a0o = tl.zeros((BLOCK_H, 128), tl.float32)
    a1e = tl.zeros((BLOCK_H, 128), tl.float32)
    a1o = tl.zeros((BLOCK_H, 128), tl.float32)
    for i in range(part * BLOCK_N, WIN, SPLIT_N * BLOCK_N):
        pos = end + 1 - WIN + i + tl.arange(0, BLOCK_N)
        wp, wvalid = _rows(Window, Current, Table, b, pos, start, width, pos <= end,
                           Q, PAGES, PAGE, 1, 528, WROWS)
        if tl.sum(wvalid.to(tl.int32), 0) > 0:
            m, l, a0e, a0o, a1e, a1o = _update(
                q0e, q0o, q1e, q1o, wp, wvalid, m, l, a0e, a0o, a1e, a1o, False
            )
    if K > 0:
        for j in range(part * BLOCK_N, K, SPLIT_N * BLOCK_N):
            slot = j + tl.arange(0, BLOCK_N)
            idx = tl.load(Ids + t * K + slot, slot < K, -1).to(tl.int64)
            last = (idx + 1) * R - 1
            active = (idx >= 0) & (last <= end)
            if tl.sum(active.to(tl.int32), 0) > 0:
                cp, cvalid = _rows(Pool, Delta, Table, b, last, start, width, active,
                                   Q, PAGES, PAGE, R, 288, CROWS)
                m, l, a0e, a0o, a1e, a1o = _update(
                    q0e, q0o, q1e, q1o, cp, cvalid, m, l, a0e, a0o, a1e, a1o, True
                )
    # Form output addresses only after both KV loops. Consume the softmax
    # statistics before interleaving each pair of accumulators for its store.
    if SPLIT_N > 1:
        base = ((t * H + h) * SPLIT_N + part) * 516
        tl.store(Out + base + 512, m, h_mask)
        tl.store(Out + base + 513, l, h_mask)
    else:
        base = (t * H + h) * 512
        sink = tl.load(Sink + h, h_mask, 0.).to(tl.float32)
        denom = tl.where(l > 0., l + tl.exp(sink - m), 1.)
    out_offsets = base[:, None] + tl.arange(0, 256)[None, :]
    a0 = tl.reshape(tl.join(a0e, a0o), (BLOCK_H, 256))
    if SPLIT_N == 1:
        a0 = (a0 / denom[:, None]).to(tl.bfloat16)
    tl.store(Out + out_offsets, a0, h_mask[:, None])
    a1 = tl.reshape(tl.join(a1e, a1o), (BLOCK_H, 256))
    if SPLIT_N == 1:
        a1 = (a1 / denom[:, None]).to(tl.bfloat16)
    tl.store(Out + out_offsets + 256, a1, h_mask[:, None])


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


def _score_key(value):
    # Float flip, with both zeroes equal and all NaNs ranked above +inf.
    bits = value.to(tl.uint32, bitcast=True)
    mag = bits & 0x7fffffff
    bits = tl.where(mag == 0, 0, bits).to(tl.uint32)
    key = bits ^ tl.where(bits >> 31 != 0, 0xffffffff, 0x80000000).to(tl.uint32)
    return tl.where(mag > 0x7f800000, 0xffffffff, key).to(tl.uint32)


_score_key = triton.jit(_score_key)


def _live_topk(Scores, Starts, Widths, Positions, Out, Q: tl.constexpr,
               R: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr,
               CHRONOLOGICAL: tl.constexpr):
    row = tl.program_id(0)
    b = row // Q
    start = tl.load(Starts + b).to(tl.int64)
    width = tl.load(Widths + b).to(tl.int64)
    end = tl.load(Positions + row).to(tl.int64) + 1
    live = tl.minimum(tl.minimum(end, start + width) // R, WIDTH)
    live = tl.where(width > 0, tl.maximum(live, 0), 0).to(tl.int32)
    out = Out + row * K
    lane = tl.arange(0, TILE)
    if live <= K:
        tl.store(out + lane, tl.where(lane < live, lane, -1), lane < K)
        return

    src = Scores + row * WIDTH
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    mask = tl.full((), 0, tl.uint32)
    rank = tl.full((), K, tl.int32)
    # rank is one-based within the surviving prefix. Bin zero is largest.
    for shift in tl.static_range(24, -1, -8):
        counts = tl.zeros((256,), tl.int32)
        for base in range(0, live, TILE):
            i = base + lane
            key = _score_key(tl.load(src + i, i < live, 0.))
            bucket = 255 - ((key >> shift) & 255).to(tl.int32)
            match = (i < live) & ((key & mask) == prefix)
            # Extra votes in the last bin cannot move a valid one-based rank.
            counts += tl.histogram(tl.where(match, bucket, 255), 256)
        ends = tl.cumsum(counts, 0)
        chosen = tl.sum((ends < rank).to(tl.int32), 0)
        rank -= tl.sum(tl.where(bins < chosen, counts, 0), 0)
        prefix = prefix | ((255 - chosen).to(tl.uint32) << shift)
        mask = mask | (tl.full((), 255, tl.uint32) << shift)

    # Exactly K-rank keys exceed the threshold. Fill the remaining slots
    # with equal keys in increasing index order, including live -inf keys.
    written = tl.full((), 0, tl.int32)
    equal = K - rank
    for base in range(0, live, TILE):
        i = base + lane
        key = _score_key(tl.load(src + i, i < live, 0.))
        gt = (i < live) & (key > prefix)
        eq = (i < live) & (key == prefix)
        dst_eq = equal + tl.cumsum(eq.to(tl.int32), 0) - 1
        tie = eq & (dst_eq < K)
        if CHRONOLOGICAL:
            # Compact in KV order directly, avoiding a separate serving sort.
            take = gt | tie
        else:
            tl.store(out + dst_eq, i, tie)
            take = gt
        dst = written + tl.cumsum(take.to(tl.int32), 0) - 1
        tl.store(out + dst, i, take)
        written += tl.sum(take.to(tl.int32), 0)
        equal += tl.sum(eq.to(tl.int32), 0)


dsv41_live_topk_kernel = triton.jit(_live_topk)


def dsv41_live_topk(scores, starts, widths, positions, ratio, k=512, *, chronological=False):
    """Select live indices per row in threshold or chronological order, padding the tail with -1."""
    if not scores.is_cuda or scores.ndim != 3 or ratio not in (1, 2) or not 1 <= k <= 512:
        raise ValueError("expected CUDA [B,Q,width], ratio 1 or 2 and k in 1..512")
    b, q, width = scores.shape
    _check(scores, "scores", scores.device, (b, q, width), (torch.float32,))
    _check(starts, "starts", scores.device, (b,), _INT)
    _check(widths, "widths", scores.device, (b,), _INT)
    _check(positions, "positions", scores.device, (b, q), _INT)
    out = scores.new_empty((b, q, k), dtype=torch.int64)
    if b and q:
        with torch.cuda.device(scores.device):
            dsv41_live_topk_kernel[(b * q,)](
                scores, starts, widths, positions, out, q, ratio, width, k, 512, chronological,
                num_warps=4,
            )
    return out


def _attention_splits(blocks, k, window):
    if not k or k + window <= 128:
        return 1
    if blocks <= 16:
        return 16
    if blocks <= 32:
        return 8
    return 4 if blocks <= 128 else 1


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
        splits = _attention_splits(b * n * h_blocks, k, sliding_window)
        partial = out if splits == 1 else q.new_empty((b * n, heads, splits, 516), dtype=torch.float32)
        dsv41_paged_csa2_attend_kernel[(b * n, h_blocks, splits)](
            q, primary_window, current_window, compressed_pool, current_compressed,
            indices, table, starts, widths, positions, attn_sink, partial,
            n, table.size(1), page_size, ratio, wrows, crows, sliding_window, k,
            heads, 16, 16, splits, num_warps=8, num_stages=1,
        )
        if splits > 1:
            dsv41_csa2_reduce_kernel[(b * n * heads,)](partial, attn_sink, out, heads, splits)
    return out
