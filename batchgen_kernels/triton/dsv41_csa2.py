"""Standalone paged CSA2 decode, verification and packed prefill."""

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


@triton.jit
def _load_fp4_indexer_68b(ptr, valid, BLOCK_K: tl.constexpr):
    # Indexer rows are 68 bytes (17 x uint32), so odd rows are 4-byte aligned,
    # never 16-byte aligned. Stride-2 uint32 loads guarantee 32-bit global loads
    # (never ld.global.v4.b32) even when candidate_blocks makes k = block * 8 + r.
    p32 = ptr.to(tl.pointer_type(tl.uint32))
    w_idx = tl.arange(0, 8)
    w0 = tl.load(p32[:, None] + (2 * w_idx)[None, :], valid[:, None], 0)
    w1 = tl.load(p32[:, None] + (2 * w_idx + 1)[None, :], valid[:, None], 0)
    words = tl.interleave(w0, w1)
    b_shift = (tl.arange(0, 4) * 8).to(tl.uint32)
    raw = tl.reshape((words[:, :, None] >> b_shift[None, None, :]) & 0xFF, (BLOCK_K, 64)).to(tl.uint8)
    exp_word = tl.load(p32 + 16, valid, 0x7F7F7F7F)
    exp_bytes = ((exp_word[:, None] >> b_shift[None, :]) & 0xFF).to(tl.uint8)
    exp = tl.reshape(tl.broadcast_to(exp_bytes[:, :, None], (BLOCK_K, 4, 16)), (BLOCK_K, 64))
    scale = decode_ue8m0_bytes(exp)
    even = (_fp4(raw & 15) * scale).to(tl.bfloat16)
    odd = (_fp4(raw >> 4) * scale).to(tl.bfloat16)
    return even, odd


# Each 64-key CTA reuses Q across eight 8-key candidate blocks.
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
    even, odd = _load_fp4_indexer_68b(ptr, valid, BLOCK_K)
    pair = tl.arange(0, 64)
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
def _kv(ptr, valid, OFFSET: tl.constexpr, COMPRESSED: tl.constexpr, VECTOR: tl.constexpr):
    p = ptr[:, None]
    mask = valid[:, None]
    d = OFFSET + tl.arange(0, 256)
    if VECTOR:
        # Both row strides preserve 16-byte alignment. Four contiguous words
        # per vector, unpacked in little-endian order before applying scales.
        WIDTH: tl.constexpr = 32 if COMPRESSED else 64
        BITS: tl.constexpr = 4 if COMPRESSED else 8
        base = tl.multiple_of(ptr.to(tl.pointer_type(tl.uint32)), 4)
        cols = OFFSET // 256 * WIDTH + tl.arange(0, WIDTH)
        words = tl.load(base[:, None] + cols[None, :], mask, 0)
        shifts = (tl.arange(0, 32 // BITS) * BITS).to(tl.uint32)
        lanes = (words[:, :, None] >> shifts[None, None, :]) & ((1 << BITS) - 1)
        payload = tl.reshape(lanes, (ptr.shape[0], 256)).to(tl.uint8)
    if COMPRESSED:
        if VECTOR:
            code = payload
        else:
            packed = tl.load(p + d[None, :] // 2, mask, 0)
            code = (packed >> ((d[None, :] & 1) * 4)) & 15
        raw = tl.load(p + 256 + d[None, :] // 16, mask, 0)
        scale = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        return (_fp4(code) * scale).to(tl.bfloat16)
    else:
        if VECTOR:
            raw = payload
        else:
            raw = tl.load(p + d[None, :], mask, 0)
        data = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = decode_ue8m0_bytes(tl.load(p + 512 + d[None, :] // 32, mask, 127))
        return (data * scale).to(tl.bfloat16)


@triton.jit
def _update(q0, q1, ptr, valid, m, l, a0, a1, COMPRESSED: tl.constexpr):
    k0 = _kv(ptr, valid, 0, COMPRESSED, False)
    score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
    k1 = _kv(ptr, valid, 256, COMPRESSED, False)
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
    qp = Query + (t * H + h[:, None]) * 512 + tl.arange(0, 256)[None, :]
    q0 = tl.load(qp, h_mask[:, None], 0.)
    q1 = tl.load(qp + 256, h_mask[:, None], 0.)
    m = tl.full((BLOCK_H,), -1.e30, tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    a0 = tl.zeros((BLOCK_H, 256), tl.float32)
    a1 = tl.zeros((BLOCK_H, 256), tl.float32)
    for i in range(part * BLOCK_N, WIN, SPLIT_N * BLOCK_N):
        pos = end + 1 - WIN + i + tl.arange(0, BLOCK_N)
        wp, wvalid = _rows(Window, Current, Table, b, pos, start, width, pos <= end,
                           Q, PAGES, PAGE, 1, 528, WROWS)
        if tl.sum(wvalid.to(tl.int32), 0) > 0:
            m, l, a0, a1 = _update(
                q0, q1, wp, wvalid, m, l, a0, a1, False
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
                m, l, a0, a1 = _update(
                    q0, q1, cp, cvalid, m, l, a0, a1, True
                )
    # Form output addresses only after both KV loops.
    if SPLIT_N > 1:
        base = ((t * H + h) * SPLIT_N + part) * 516
        tl.store(Out + base + 512, m, h_mask)
        tl.store(Out + base + 513, l, h_mask)
    else:
        base = (t * H + h) * 512
        sink = tl.load(Sink + h, h_mask, 0.).to(tl.float32)
        denom = tl.where(l > 0., l + tl.exp(sink - m), 1.)
    out_offsets = base[:, None] + tl.arange(0, 256)[None, :]
    if SPLIT_N == 1:
        a0 = (a0 / denom[:, None]).to(tl.bfloat16)
    tl.store(Out + out_offsets, a0, h_mask[:, None])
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
            max_k, ratio, page_size, candidate_blocks, candidate_block_size, *,
            compact=False, block_k=64):
    if block_k not in (32, 64):
        raise ValueError("expected block_k=32 or 64")
    b, n = _metadata(q, 32, 128, table, starts, widths, positions, page_size)
    if ratio not in (1, 2) or not 0 <= max_k <= 131072 // ratio or candidate_block_size != 8:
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
    tiles = triton.cdiv(max_k, block_k)
    if candidate_blocks is not None:
        if not compact:
            out.fill_(-torch.inf)
        tiles = triton.cdiv(c, block_k // candidate_block_size)
    if tiles and (max_k or compact):
        with torch.cuda.device(q.device):
            warps = 8 if torch.cuda.get_device_capability(q.device)[0] >= 12 else 4
            dsv41_paged_fp4_indexer_scores_kernel[(b * n, tiles)](
                q, coeff, indexer_pool, delta_keys, table, starts, widths, positions,
                candidate_blocks, out, key_ids, n, table.size(1), page_size, ratio, rows,
                max_k, c, block_k, candidate_block_size, num_warps=warps, num_stages=2,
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
               R: tl.constexpr, WIDTH, K: tl.constexpr, TILE: tl.constexpr,
               CHRONOLOGICAL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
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


dsv41_live_topk_kernel = triton.jit(do_not_specialize=["WIDTH"])(_live_topk)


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
    if blocks <= 8:
        return 16
    if blocks <= 16:
        return 8
    if blocks <= 32:
        return 4
    if blocks <= 64:
        return 2
    return 1


def dsv41_paged_csa2_attend(
    q, primary_window, current_window, compressed_pool, current_compressed,
    indices, table, starts, widths, positions, attn_sink, ratio,
    sliding_window=128, page_size=64, *, block_n=None,
):
    """Attend to visible rows. Absent pools use clamped private rows as in CSA2Batch.read."""
    if block_n is not None and block_n not in (16, 32):
        raise ValueError("expected block_n=16 or 32")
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
    if block_n is None:
        block_n = 32 if torch.cuda.get_device_capability(q.device)[0] == 9 and b * n * h_blocks >= 32 else 16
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
            heads, 16, block_n, splits, num_warps=8, num_stages=1,
        )
        if splits > 1:
            dsv41_csa2_reduce_kernel[(b * n * heads,)](partial, attn_sink, out, heads, splits)
    return out


# Packed prefill reads fully published pages. No per-sequence private delta.
@triton.jit
def _varlen_rows(Pool, Table, row, pos, active, N: tl.constexpr, PAGES: tl.constexpr,
                 R: tl.constexpr, SIZE: tl.constexpr, COUNT: tl.constexpr):
    col = pos // 64
    active = active & (row >= 0) & (row < N) & (pos >= 0) & (col < PAGES)
    page = tl.load(Table + row * PAGES + col, active, -1).to(tl.int64)
    offset = page * (64 // R) + (pos % 64) // R
    return Pool + offset * SIZE, active & (page >= 0) & (page < COUNT)


@triton.jit
def dsv41_varlen_fp4_indexer_scores_kernel(
    Query, Weights, Rows, Positions, Table, Pool, Blocks, Out,
    N: tl.constexpr, PAGES: tl.constexpr, R: tl.constexpr,
    COUNT: tl.constexpr, WIDTH: tl.constexpr, C: tl.constexpr, COMPACT: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row = tl.load(Rows + t).to(tl.int64)
    live = tl.minimum((tl.load(Positions + t).to(tl.int64) + 1) // R, WIDTH)
    base = tl.program_id(1) * 64
    lane = tl.arange(0, 64)
    dst = Out + t * WIDTH
    if C:
        slot = (base + lane) // 8
        block = tl.load(Blocks + t * C + slot, slot < C, -1).to(tl.int64)
        k = block * 8 + lane % 8
        active = (block >= 0) & (k < live)
        if COMPACT:
            dst = Out + t * (C * 8)
        if tl.sum(active.to(tl.int32), 0) == 0:
            if COMPACT:
                tl.store(dst + base + lane, -float("inf"), slot < C)
            return
    else:
        k = (base + lane).to(tl.int64)
        if base >= live:
            tl.store(dst + k, -float("inf"), k < WIDTH)
            return
        active = k < live
    ptr, valid = _varlen_rows(Pool, Table, row, (k + 1) * R - 1, active,
                              N, PAGES, R, 68, COUNT)
    even, odd = _load_fp4_indexer_68b(ptr, valid, 64)
    h = tl.arange(0, 32)
    qp = Query + (t * 32 + h[:, None]) * 128 + 2 * lane[None, :]
    dots = tl.dot(tl.load(qp), tl.trans(even), out_dtype=tl.float32)
    dots += tl.dot(tl.load(qp + 1), tl.trans(odd), out_dtype=tl.float32)
    weight = tl.load(Weights + t * 32 + h).to(tl.float32)
    scores = tl.sum(tl.maximum(dots, 0.) * weight[:, None], 0)
    if COMPACT:
        tl.store(dst + base + lane, tl.where(valid, scores, -float("inf")), slot < C)
    elif C:
        tl.store(dst + k, scores, valid)
    else:
        tl.store(dst + k, tl.where(valid, scores, -float("inf")), k < WIDTH)


def _varlen_metadata(q, heads, dim, rows, positions, table):
    if q.ndim != 3 or table.ndim != 2 or not table.numel():
        raise ValueError("expected flat q and nonempty 2D page_table")
    t = q.size(0)
    _check(q, "q", q.device, (t, heads, dim), (torch.bfloat16,))
    _check(rows, "row_of_tok", q.device, (t,), (torch.int32,))
    _check(positions, "positions", q.device, (t,), (torch.int32,))
    _check(table, "page_table", q.device, table.shape, (torch.int32,))
    return t


def _varlen_pool(pool, name, device, ratio, size):
    if pool.ndim != 3:
        raise ValueError(f"expected paged {name}")
    _check(pool, name, device, (pool.size(0), 64 // ratio, size), (torch.uint8,))


def _varlen_index(q, weights, row_of_tok, positions, page_table, indexer, ratio,
                  max_context, candidate_blocks, q_tile_size, topk, return_candidate_blocks):
    t = _varlen_metadata(q, 32, 128, row_of_tok, positions, page_table)
    if ratio not in (1, 2) or max_context < 0 or q_tile_size < 1:
        raise ValueError("invalid ratio, max_context or q_tile_size")
    _check(weights, "weights", q.device, (t, 32), _REAL)
    _varlen_pool(indexer, "indexer", q.device, ratio, 68)
    c = 0
    if candidate_blocks is not None:
        c = candidate_blocks.size(-1)
        _check(candidate_blocks, "candidate_blocks", q.device, (t, c), _INT)
    if not q.is_cuda:
        raise ValueError("expected CUDA tensors")
    width = max_context // ratio
    compact = topk is not None and 0 < c <= 128 and c * 8 < width
    stride = c * 8 if compact else width
    tiles = triton.cdiv(width if candidate_blocks is None else c * 8, 64)
    # Only the dense scores API retains all T rows. Reuse a single scratch
    # allocation across tiles for serving, including the short final tile.
    scratch = q.new_empty((min(t, q_tile_size) if topk else t, stride), dtype=torch.float32)
    if topk:
        result = q.new_empty((t, topk), dtype=torch.int32)
        starts = positions.new_zeros((1,))
        widths = positions.new_full((1,), stride if compact else max_context)
        if compact:
            # Absolute visibility is already applied by the scoring kernel.
            compact_end = positions.new_full((min(t, q_tile_size),), stride - 1)
    if return_candidate_blocks:
        candidates = q.new_full((t, 2048), -1, dtype=torch.int32)
    with torch.cuda.device(q.device):
        for start in range(0, t, q_tile_size):
            stop = min(t, start + q_tile_size)
            sl = slice(start, stop)
            scores = scratch[:stop - start] if topk else scratch[sl]
            blocks = None
            if compact:
                # Preserve the dense radix selector's increasing-ID tie break.
                # Duplicate blocks must not vote twice, even across CTA boundaries.
                blocks = candidate_blocks[sl].sort(dim=1).values
                duplicate = blocks[:, 1:] == blocks[:, :-1]
                blocks[:, 1:].masked_fill_(duplicate, -1)
            elif candidate_blocks is not None:
                scores.fill_(-torch.inf)
                blocks = candidate_blocks[sl]
            if tiles and width:
                dsv41_varlen_fp4_indexer_scores_kernel[(stop - start, tiles)](
                    q[sl], weights[sl], row_of_tok[sl], positions[sl], page_table,
                    indexer, blocks, scores, *page_table.shape, ratio, indexer.size(0),
                    width, c, compact, num_warps=4, num_stages=2,
                )
            if topk:
                # One synthetic batch row per tile. Absolute positions determine
                # live lengths independently, even for interleaved sequences.
                dsv41_live_topk_kernel[(stop - start,)](
                    scores, starts, widths, compact_end[:stop - start] if compact else positions[sl],
                    result[sl], stop - start, 1 if compact else ratio, stride, topk, 512,
                    True, num_warps=4,
                )
                if compact:
                    ids = result[sl]
                    slot = ids.clamp_min(0).long()
                    valid = (ids >= 0) & (scores.gather(1, slot) != -torch.inf)
                    keys = blocks.gather(1, slot // 8) * 8 + slot % 8
                    # -inf ties are always at the tail of the ranked set, but
                    # chronological output can interleave holes with real keys.
                    ordered = keys.masked_fill_(~valid, width).sort(dim=1).values
                    ids.copy_(ordered.masked_fill_(ordered == width, -1))
                    if return_candidate_blocks:
                        # All distinct live blocks fit in the 2048 output slots.
                        live = (scores.view(stop - start, c, 8) != -torch.inf).any(-1)
                        kept = blocks.long().masked_fill_(~live, width).sort(dim=1).values
                        candidates[sl, :c].copy_(kept.masked_fill_(kept == width, -1))
                    continue
                if width:
                    ids = result[sl]
                    values = scores.gather(1, ids.clamp_min(0).long())
                    ids.masked_fill_((ids < 0) | (values == -torch.inf), width)
                    ordered = ids.sort(dim=1).values
                    ids.copy_(ordered.masked_fill_(ordered == width, -1))
                if return_candidate_blocks and width:
                    padded = torch.nn.functional.pad(scores, (0, -width % 8), value=-torch.inf)
                    pooled = padded.view(stop - start, -1, 8).amax(-1)
                    newest = ((positions[sl].long() + 1) // ratio - 1) // 8
                    last = newest.clamp(0, pooled.size(1) - 1)[:, None]
                    value = pooled.gather(1, last)
                    pooled.scatter_(1, last, value.masked_fill(value > -torch.inf, torch.inf))
                    _select_varlen(pooled, candidates[sl])
    if not topk:
        return scratch
    return (result, candidates) if return_candidate_blocks else result


def _select_varlen(scores, out):
    # Match eager topk tie selection at the masked row width. Move holes
    # (including missing pages and filtered blocks) behind all live IDs.
    width = scores.size(1)
    k = min(out.size(1), width)
    values, ids = scores.topk(k, dim=1, sorted=False)
    ids.masked_fill_(values == -torch.inf, width)
    ordered = ids.sort(dim=1).values
    out[:, :k].copy_(ordered.masked_fill_(ordered == width, -1))


def dsv41_varlen_fp4_indexer_scores(
    q, weights, row_of_tok, positions, page_table, indexer, ratio, max_context,
    candidate_blocks=None, q_tile_size=1024,
):
    """Dense FP32 scores [T, max_context // ratio], with -inf for invisible keys."""
    return _varlen_index(q, weights, row_of_tok, positions, page_table, indexer, ratio,
                         max_context, candidate_blocks, q_tile_size, None, False)


def dsv41_varlen_fp4_indexer_topk(
    q, weights, row_of_tok, positions, page_table, indexer, ratio, max_context,
    topk=512, candidate_blocks=None, return_candidate_blocks=False, q_tile_size=1024,
):
    """Chronological int32 IDs, padded with -1, optionally with 2048 eight-key block IDs."""
    if not 1 <= topk <= 512:
        raise ValueError("expected topk in 1..512")
    return _varlen_index(q, weights, row_of_tok, positions, page_table, indexer, ratio,
                         max_context, candidate_blocks, q_tile_size, topk, return_candidate_blocks)

@triton.jit
def _varlen_step(q0, q1, k0, k1, valid, m, l, a0, a1, scale):
    score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
    score += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
    score = tl.where(valid[None, :], score * scale, -float("inf"))
    peak = tl.maximum(m, tl.max(score, 1))
    alpha = tl.exp(m - peak)
    p = tl.exp(score - peak[:, None])
    total = l * alpha + tl.sum(p, 1)
    prob = p.to(tl.bfloat16)
    a0 = tl.dot(prob, k0, a0 * alpha[:, None], out_dtype=tl.float32)
    a1 = tl.dot(prob, k1, a1 * alpha[:, None], out_dtype=tl.float32)
    return peak, total, a0, a1


@triton.jit
def _varlen_update(q0, q1, ptr, valid, m, l, a0, a1, scale,
                   COMPRESSED: tl.constexpr, VECTOR: tl.constexpr):
    # Fetch 32 keys together but keep the two original 16-key online softmax
    # updates. A single 32-key maximum changes BF16 probability rounding.
    k0 = _kv(ptr, valid, 0, COMPRESSED, VECTOR)
    k1 = _kv(ptr, valid, 256, COMPRESSED, VECTOR)
    if ptr.shape[0] == 16:
        return _varlen_step(q0, q1, k0, k1, valid, m, l, a0, a1, scale)
    lo0, hi0 = tl.split(tl.permute(tl.reshape(k0, (2, 16, 256)), (1, 2, 0)))
    lo1, hi1 = tl.split(tl.permute(tl.reshape(k1, (2, 16, 256)), (1, 2, 0)))
    lo, hi = tl.split(tl.trans(tl.reshape(valid.to(tl.int32), (2, 16))))
    m, l, a0, a1 = _varlen_step(q0, q1, lo0, lo1, lo != 0, m, l, a0, a1, scale)
    return _varlen_step(q0, q1, hi0, hi1, hi != 0, m, l, a0, a1, scale)


@triton.jit
def dsv41_varlen_csa2_attend_kernel(
    Query, Rows, Positions, Table, Window, Pool, Ids, Sink, Scale, Out,
    N: tl.constexpr, PAGES: tl.constexpr, R: tl.constexpr, WCOUNT: tl.constexpr,
    CCOUNT: tl.constexpr, WIN: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, VECTOR: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row = tl.load(Rows + t).to(tl.int64)
    end = tl.load(Positions + t).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    offsets = (t * H + h[:, None]) * 512 + tl.arange(0, 256)[None, :]
    q0 = tl.load(Query + offsets, h[:, None] < H, 0.)
    q1 = tl.load(Query + offsets + 256, h[:, None] < H, 0.)
    m = tl.full((BLOCK_H,), -1.e30, tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    a0 = tl.zeros((BLOCK_H, 256), tl.float32)
    a1 = tl.zeros((BLOCK_H, 256), tl.float32)
    for i in range(0, WIN, BLOCK_N):
        pos = end + 1 - WIN + i + tl.arange(0, BLOCK_N)
        ptr, valid = _varlen_rows(Window, Table, row, pos, pos <= end,
                                  N, PAGES, 1, 528, WCOUNT)
        m, l, a0, a1 = _varlen_update(q0, q1, ptr, valid, m, l, a0, a1, Scale, False, VECTOR)
    if K > 0:
        for j in range(0, K, BLOCK_N):
            slot = j + tl.arange(0, BLOCK_N)
            idx = tl.load(Ids + t * K + slot, slot < K, -1).to(tl.int64)
            last = (idx + 1) * R - 1
            ptr, valid = _varlen_rows(Pool, Table, row, last, (idx >= 0) & (last <= end),
                                      N, PAGES, R, 288, CCOUNT)
            if tl.sum(valid.to(tl.int32), 0) > 0:
                m, l, a0, a1 = _varlen_update(q0, q1, ptr, valid, m, l, a0, a1, Scale, True, VECTOR)
    sink = tl.load(Sink + h, h < H, 0.)
    denom = tl.where(l > 0., l + tl.exp(sink - m), 1.)
    tl.store(Out + offsets, (a0 / denom[:, None]).to(tl.bfloat16), h[:, None] < H)
    tl.store(Out + offsets + 256, (a1 / denom[:, None]).to(tl.bfloat16), h[:, None] < H)


def dsv41_varlen_csa2_attend(
    q, row_of_tok, positions, page_table, window_kv, compressed=None, indices=None,
    attn_sink=None, scale=512 ** -0.5, window=128, ratio=2,
):
    """Fused flat prefill over the causal window and optional compressed key IDs."""
    heads = q.size(1) if q.ndim == 3 else 0
    if heads not in (8, 16, 32, 64) or not 1 <= window <= 128:
        raise ValueError("invalid attention heads or window")
    t = _varlen_metadata(q, heads, 512, row_of_tok, positions, page_table)
    _varlen_pool(window_kv, "window_kv", q.device, 1, 528)
    _check(attn_sink, "attn_sink", q.device, (heads,), (torch.float32,))
    k = count = 0
    if compressed is not None or indices is not None:
        if compressed is None or indices is None or ratio not in (1, 2):
            raise ValueError("expected compressed KV and indices with ratio 1 or 2")
        _varlen_pool(compressed, "compressed", q.device, ratio, 288)
        count = compressed.size(0)
        k = indices.size(-1)
        _check(indices, "indices", q.device, (t, k), _INT)
        if k > 512:
            raise ValueError("at most 512 selected keys")
    if not q.is_cuda:
        raise ValueError("expected CUDA tensors")
    out = torch.empty_like(q)
    if t:
        with torch.cuda.device(q.device):
            block_h = 32 if heads >= 32 else 16
            vector = window_kv.data_ptr() % 16 == 0 and (not k or compressed.data_ptr() % 16 == 0)
            dsv41_varlen_csa2_attend_kernel[(t, triton.cdiv(heads, block_h))](
                q, row_of_tok, positions, page_table, window_kv, compressed, indices,
                attn_sink, scale, out, *page_table.shape, ratio, window_kv.size(0),
                count, window, k, heads, block_h, 32, vector, num_warps=8, num_stages=2,
            )
    return out
