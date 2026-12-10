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
