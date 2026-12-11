"""Hopper kernels for paged sliding attention and host-mapped Engram embeddings."""
import triton
import triton.language as tl


@triton.jit
def swa_rows_kernel(POS, SLOT, TABLE, OUT, LENGTH, PAGE: tl.constexpr,
                    TABLE_STRIDE: tl.constexpr, TABLE_WIDTH: tl.constexpr):
    row = tl.program_id(0)
    p = tl.load(POS + row)
    slot = tl.load(SLOT + row)
    col = tl.arange(0, 512)
    logical = tl.maximum(0, p - 511) + col
    page_index = logical // PAGE
    live = (slot >= 0) & (logical <= p) & (page_index < TABLE_WIDTH)
    page = tl.load(TABLE + slot * TABLE_STRIDE + page_index, live, other=-1)
    tl.store(OUT + row * 512 + col, tl.where(page >= 0, page * PAGE + logical % PAGE, -1))
    tl.store(LENGTH + row, tl.where(slot >= 0, tl.maximum(0, tl.minimum(512, p + 1)), 0))


@triton.jit
def engram_lookup_kernel(TABLE, BUCKET, GAMMA, OUT, HEADS: tl.constexpr, DIM: tl.constexpr,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    head = row % HEADS
    bucket = tl.load(BUCKET + row).to(tl.int64)
    col = tl.arange(0, BLOCK)
    table = TABLE.to(tl.pointer_type(tl.bfloat16))
    emb = tl.load(table + bucket * DIM + col, (bucket >= 0) & (col < DIM), other=0).to(tl.float32)
    norm = tl.rsqrt(tl.sum(emb * emb, 0) / DIM + 0.00000011920928955078125)
    gamma = tl.load(GAMMA + head * DIM + col, col < DIM, other=0)
    tl.store(OUT + row * DIM + col, emb * norm * gamma, col < DIM)


@triton.jit
def index_decode_write_kernel(PAGES, RING, RAW, KEYS, SCALE, POS, SLOT, STATE_SLOT, PAGE_TABLE,
                              TABLE_STRIDE: tl.constexpr):
    row = tl.program_id(0)
    p = tl.load(POS + row)
    slot = tl.load(SLOT + row)
    live = (slot >= 0) & (p >= 0)
    col = tl.arange(0, 128)
    raw = tl.load(RAW + row * 128 + col)
    ring = RING + (tl.load(STATE_SLOT + row).to(tl.int64) * 4 + p % 4) * 131
    tl.store(ring + col, raw.to(tl.float32), live)
    for axis in tl.static_range(3):
        tl.store(ring + 128 + axis, p.to(tl.float32), live)
    complete = live & (p % 4 == 3)
    g = p // 4
    page = tl.load(PAGE_TABLE + slot * TABLE_STRIDE + g // 64, complete, other=0)
    base = PAGES + page.to(tl.int64) * 64 * 132
    key = tl.load(KEYS + row * 128 + col)
    tl.store(base + (g % 64) * 128 + col, key, complete)
    scales = (base + 64 * 128).to(tl.pointer_type(tl.float32))
    tl.store(scales + g % 64, tl.load(SCALE + row), complete)


@triton.jit
def append_mla_kernel(CACHE, SRC, ROW, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    dst = tl.load(ROW + i).to(tl.int64)
    j = tl.arange(0, BLOCK)
    values = tl.load(SRC + i * WIDTH + j, j < WIDTH, 0)
    tl.store(CACHE + dst * WIDTH + j, values, (dst >= 0) & (j < WIDTH))


@triton.jit
def append_and_stage_mla_kernel(CACHE, SRC, ROW, STAGE, STAGE_ROW,
                                WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Append live rows into CACHE and mirror the committed cache row into STAGE.

    Live rows (ROW[i] >= 0) write SRC to both CACHE[dst] and STAGE[i].
    Frozen/completed rows (ROW[i] < 0, STAGE_ROW[i] >= 0) leave CACHE untouched
    and stage their already-committed CACHE[STAGE_ROW[i]] row so host-KV append
    flushes remain idempotent instead of overwriting with unmasked garbage.
    """
    i = tl.program_id(0)
    dst = tl.load(ROW + i).to(tl.int64)
    j = tl.arange(0, BLOCK)
    mask = j < WIDTH
    if dst >= 0:
        values = tl.load(SRC + i * WIDTH + j, mask, 0)
        tl.store(CACHE + dst * WIDTH + j, values, mask)
        tl.store(STAGE + i * WIDTH + j, values, mask)
    else:
        s_dst = tl.load(STAGE_ROW + i).to(tl.int64)
        cached = tl.load(CACHE + s_dst * WIDTH + j, (s_dst >= 0) & mask, 0)
        tl.store(STAGE + i * WIDTH + j, cached, mask)


@triton.jit
def commit_index_state_kernel(ARENA, POOL, RING, PAGE_TABLE, HOST_PAGE,
                              POS, STATE_SLOT, PAGE_TOKENS: tl.constexpr,
                              RECORD: tl.constexpr, LAYERS: tl.constexpr,
                              LAYER: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    p = tl.load(POS + row)
    page = tl.load(HOST_PAGE + row).to(tl.int64)
    slot = tl.load(STATE_SLOT + row).to(tl.int64)
    live = (page >= 0) & (p >= 0) & (slot >= 0)
    base = ARENA.to(tl.pointer_type(tl.uint8)) + page * RECORD
    groups = PAGE_TOKENS // 4
    if live:
        if p % 4 == 3:
            group = p // 4
            src = tl.load(PAGE_TABLE + row * COLS + group // 64).to(tl.int64)
            packed = POOL + src * (64 * 132)
            dst = base + 24 + (LAYER * groups + group % groups) * 132
            k_group = tl.arange(0, 128)
            tl.store(dst + k_group, tl.load(packed + (group % 64) * 128 + k_group))
            scale = tl.load((packed + 8192).to(tl.pointer_type(tl.float32)) + group % 64)
            tl.store((dst + 128).to(tl.pointer_type(tl.float32)), scale)
        else:
            k_tail = tl.arange(0, 1024)
            tails = (base + 24 + LAYERS * groups * 132).to(tl.pointer_type(tl.float32))
            raw = tl.load(RING + slot * 524 + k_tail, k_tail < 524, 0.0)
            tl.store(tails + LAYER * 524 + k_tail, raw, k_tail < 524)


@triton.jit
def commit_raw_history_kernel(ARENA, HISTORY, IDS, POS, STATE_SLOT, HOST_PAGE,
                              RECORD: tl.constexpr, PUBLISH: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(STATE_SLOT + row).to(tl.int64)
    if slot >= 0:
        p = tl.load(POS + row).to(tl.int64)
        previous = tl.load(HISTORY + 2 * slot + 1)
        token = tl.load(IDS + row).to(tl.int64)
        tl.store(HISTORY + 2 * slot, previous)
        tl.store(HISTORY + 2 * slot + 1, token)
        if PUBLISH:
            page = tl.load(HOST_PAGE + row).to(tl.int64)
            if page >= 0:
                base = (ARENA.to(tl.pointer_type(tl.uint8)) + page * RECORD).to(tl.pointer_type(tl.int64))
                tl.store(base + 1, previous)
                tl.store(base + 2, token)
                tl.store(base, p + 1)


@triton.jit
def restore_index_groups_kernel(ARENA, POOL, HOST_TABLE, GROUP_TABLE, LENGTHS,
                                host_cols, group_cols, layer,
                                PAGE_GROUPS: tl.constexpr, RECORD: tl.constexpr):
    """Restore one DSA layer's compressed groups directly from zero-copy host arena."""
    seq = tl.program_id(0)
    g = tl.program_id(1)
    n_groups = tl.load(LENGTHS + seq) // 4
    if g >= n_groups:
        return
    hp = tl.load(HOST_TABLE + seq * host_cols + g // PAGE_GROUPS).to(tl.int64)
    dp = tl.load(GROUP_TABLE + seq * group_cols + g // 64).to(tl.int64)
    if hp < 0 or dp < 0:
        return
    src = ARENA.to(tl.pointer_type(tl.uint8)) + hp * RECORD + 24 + (layer * PAGE_GROUPS + g % PAGE_GROUPS) * 132
    dst = POOL + dp * (64 * 132)
    col = tl.arange(0, 128)
    tl.store(dst + (g % 64) * 128 + col, tl.load(src + col))
    scale = tl.load((src + 128).to(tl.pointer_type(tl.float32)))
    tl.store((dst + 8192).to(tl.pointer_type(tl.float32)) + g % 64, scale)


@triton.jit
def restore_index_tail_kernel(ARENA, RING, HOST_TABLE, LENGTHS, STATE_SLOTS,
                              host_cols, layer,
                              PAGE_TOKENS: tl.constexpr, PAGE_GROUPS: tl.constexpr,
                              RECORD: tl.constexpr, LAYERS: tl.constexpr):
    """Restore one DSA layer's 4-row partial tail directly from zero-copy host arena."""
    seq = tl.program_id(0)
    slot = tl.load(STATE_SLOTS + seq).to(tl.int64)
    if slot < 0:
        return
    length = tl.load(LENGTHS + seq)
    k = tl.arange(0, 1024)
    mask = k < 524
    val = tl.zeros((1024,), dtype=tl.float32)
    if length > 0 and (length % 4) != 0:
        last_idx = (length - 1) // PAGE_TOKENS
        hp = tl.load(HOST_TABLE + seq * host_cols + last_idx).to(tl.int64)
        if hp >= 0:
            tails = (ARENA.to(tl.pointer_type(tl.uint8)) + hp * RECORD + 24 + LAYERS * PAGE_GROUPS * 132).to(tl.pointer_type(tl.float32))
            val = tl.load(tails + layer * 524 + k, mask=mask, other=0.0)
    tl.store(RING + slot * 524 + k, val, mask=mask)


@triton.jit
def restore_raw_history_kernel(ARENA, HISTORY, HOST_TABLE, LENGTHS, STATE_SLOTS,
                               host_cols,
                               PAGE_TOKENS: tl.constexpr, RECORD: tl.constexpr,
                               PAD_ID: tl.constexpr):
    """Restore 2-token raw Engram history for all fresh sequences in one launch."""
    seq = tl.program_id(0)
    slot = tl.load(STATE_SLOTS + seq).to(tl.int64)
    if slot < 0:
        return
    length = tl.load(LENGTHS + seq)
    id0 = tl.full((), PAD_ID, dtype=tl.int64)
    id1 = tl.full((), PAD_ID, dtype=tl.int64)
    if length > 0:
        last_idx = (length - 1) // PAGE_TOKENS
        hp = tl.load(HOST_TABLE + seq * host_cols + last_idx).to(tl.int64)
        if hp >= 0:
            base = (ARENA.to(tl.pointer_type(tl.uint8)) + hp * RECORD).to(tl.pointer_type(tl.int64))
            id0 = tl.load(base + 1)
            id1 = tl.load(base + 2)
    tl.store(HISTORY + 2 * slot, id0)
    tl.store(HISTORY + 2 * slot + 1, id1)


@triton.jit
def store_prefill_index_groups_kernel(ARENA, POOL, HOST_TABLE, GROUP_TABLE,
                                      STARTS, ENDS, SHIFTS,
                                      host_cols, group_cols, layer,
                                      PAGE_GROUPS: tl.constexpr, RECORD: tl.constexpr):
    """Store one DSA layer's newly computed prefill groups directly into host arena."""
    seq = tl.program_id(0)
    rel_g = tl.program_id(1)
    start_g = tl.load(STARTS + seq) // 4
    end_g = tl.load(ENDS + seq) // 4
    g = start_g + rel_g
    if g >= end_g:
        return
    shift_g = tl.load(SHIFTS + seq) // 4
    dst_g = g - shift_g
    hp = tl.load(HOST_TABLE + seq * host_cols + dst_g // PAGE_GROUPS).to(tl.int64)
    dp = tl.load(GROUP_TABLE + seq * group_cols + g // 64).to(tl.int64)
    if hp < 0 or dp < 0:
        return
    src = POOL + dp * (64 * 132)
    dst = ARENA.to(tl.pointer_type(tl.uint8)) + hp * RECORD + 24 + (layer * PAGE_GROUPS + dst_g % PAGE_GROUPS) * 132
    col = tl.arange(0, 128)
    tl.store(dst + col, tl.load(src + (g % 64) * 128 + col))
    scale = tl.load((src + 8192).to(tl.pointer_type(tl.float32)) + g % 64)
    tl.store((dst + 128).to(tl.pointer_type(tl.float32)), scale)


@triton.jit
def store_prefill_index_tail_kernel(ARENA, RING, HOST_TABLE, ENDS, SHIFTS,
                                    host_cols, layer,
                                    PAGE_TOKENS: tl.constexpr, PAGE_GROUPS: tl.constexpr,
                                    RECORD: tl.constexpr, LAYERS: tl.constexpr):
    """Store one DSA layer's partial prefill endpoint tail directly into host arena."""
    seq = tl.program_id(0)
    end = tl.load(ENDS + seq)
    if end <= 0 or (end % 4) == 0:
        return
    shift = tl.load(SHIFTS + seq)
    last_idx = (end - shift - 1) // PAGE_TOKENS
    hp = tl.load(HOST_TABLE + seq * host_cols + last_idx).to(tl.int64)
    if hp < 0:
        return
    k = tl.arange(0, 1024)
    mask = k < 524
    raw = tl.load(RING + seq * 524 + k, mask=mask, other=0.0)
    tails = (ARENA.to(tl.pointer_type(tl.uint8)) + hp * RECORD + 24 + LAYERS * PAGE_GROUPS * 132).to(tl.pointer_type(tl.float32))
    tl.store(tails + layer * 524 + k, raw, mask=mask)


@triton.jit
def fp8_masked_route_kernel(IDS, MASKED_M, POSITIONS, SOURCES, SLOTS,
                            EXPERTS: tl.constexpr, TOPK: tl.constexpr,
                            MAX_M: tl.constexpr, TILE: tl.constexpr):
    """Assign each local (token, slot) to (expert, local_row) for masked DeepGEMM."""
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = idx < SLOTS
    e = tl.load(IDS + idx, mask=mask, other=-1)
    live = mask & (e >= 0) & (e < EXPERTS)
    row = tl.atomic_add(MASKED_M + e, 1, mask=live, sem="relaxed")
    flat = e * MAX_M + row
    tl.store(POSITIONS + idx, tl.where(live, flat, -1), mask=mask)
    tl.store(SOURCES + flat, idx // TOPK, mask=live)


@triton.jit
def fp8_masked_gather_quant_kernel(X, SOURCES, MASKED_M, OUT_FP8, OUT_SCALE,
                                   STRIDE_XM, H: tl.constexpr, MAX_M: tl.constexpr,
                                   NUM_GROUPS: tl.constexpr,
                                   FP8_MAX: tl.constexpr, FP8_MIN: tl.constexpr,
                                   BLOCK_K: tl.constexpr):
    """Gather BF16 tokens and quantize to FP8 + MN-major scales for live rows only."""
    g = tl.program_id(0)
    row_blk = tl.program_id(1)
    e = tl.program_id(2)
    row_step = tl.num_programs(1)
    live_rows = tl.load(MASKED_M + e)
    offs_k = g * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < H
    src_base = SOURCES + e.to(tl.int64) * MAX_M
    out_base = OUT_FP8 + e.to(tl.int64) * MAX_M * H + offs_k
    # MN-major scale layout: [E, NUM_GROUPS, MAX_M] contiguous -> viewed [E, MAX_M, NUM_GROUPS]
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
def fp8_masked_clamped_swiglu_quant_kernel(PAIR, MASKED_M, OUT_FP8, OUT_SCALE,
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
    live_rows = tl.load(MASKED_M + e)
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


@triton.jit
def fp8_contig_count_kernel(IDS, COUNTS, SLOTS, EXPERTS: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    e = tl.load(IDS + idx, idx < SLOTS, -1)
    tl.atomic_add(COUNTS + e, 1, mask=(e >= 0) & (e < EXPERTS), sem="relaxed")


@triton.jit
def fp8_contig_offsets_kernel(COUNTS, CURSOR, EXPERTS: tl.constexpr, ALIGN: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    count = tl.load(COUNTS + idx, idx < EXPERTS, 0)
    length = tl.cdiv(count, ALIGN) * ALIGN
    tl.store(CURSOR + idx, tl.cumsum(length, axis=0) - length, idx < EXPERTS)


@triton.jit
def fp8_contig_route_kernel(IDS, CURSOR, POSITIONS, LAYOUT, SOURCES, SLOTS,
                            EXPERTS: tl.constexpr, TOPK: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    e = tl.load(IDS + idx, idx < SLOTS, -1)
    live = (e >= 0) & (e < EXPERTS)
    row = tl.atomic_add(CURSOR + e, 1, mask=live, sem="relaxed")
    tl.store(POSITIONS + idx, tl.where(live, row, -1), idx < SLOTS)
    tl.store(LAYOUT + row, e, live)
    tl.store(SOURCES + row, idx // TOPK, live)


@triton.jit
def fp8_contig_gather_kernel(X, SOURCES, LAYOUT, RESULT, STRIDE_X, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(LAYOUT + row) >= 0
    src = tl.load(SOURCES + row)
    val = tl.load(X + src.to(tl.int64) * STRIDE_X + col, live & (col < H), 0.0)
    tl.store(RESULT + row.to(tl.int64) * H + col, val, col < H)


@triton.jit
def fp8_contig_clamped_swiglu_kernel(PAIR, LAYOUT, OUT, N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N
    if tl.load(LAYOUT + row) < 0:
        tl.store(OUT + row * N + col, tl.zeros((BLOCK,), dtype=OUT.dtype.element_ty), mask)
        return
    gate = tl.minimum(tl.load(PAIR + row * (2 * N) + col, mask, 0.0).to(tl.float32), LIMIT)
    up = tl.load(PAIR + row * (2 * N) + N + col, mask, 0.0).to(tl.float32)
    up = tl.maximum(-LIMIT, tl.minimum(up, LIMIT))
    tl.store(OUT + row * N + col, (gate * tl.sigmoid(gate) * up).to(OUT.dtype.element_ty), mask)
