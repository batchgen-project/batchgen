"""Standalone PyTorch/Triton sparse MLA and group-scaled FP8 cache writes for SM120."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _write_row(base, values, scales, rope):
    group = tl.arange(0, 4)
    col = tl.arange(0, 128)
    keys = base.to(tl.pointer_type(tl.float8e4nv))
    tl.store(keys + group[:, None] * 128 + col[None, :], values)
    tl.store((base + 512).to(tl.pointer_type(tl.float32)) + group, scales)
    tl.store((base + 528).to(tl.pointer_type(tl.bfloat16)) + tl.arange(0, 64), rope)


@triton.jit
def _pack_kernel(src, cache, slots, stage, stage_slots, capacity,
                 SCATTER: tl.constexpr, STAGE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    dst = i
    if SCATTER:
        dst = tl.load(slots + i).to(tl.int64)
    if (dst >= 0) & (dst < capacity):
        row = src + i * 576
        offsets = tl.arange(0, 4)[:, None] * 128 + tl.arange(0, 128)[None, :]
        x = tl.load(row + offsets).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-6)
        scales = tl.div_rn(amax, 448.0)
        values = tl.clamp(tl.div_rn(x, scales[:, None]), -448.0, 448.0)
        rope = tl.load(row + 512 + tl.arange(0, 64))
        _write_row(cache + dst * 656, values, scales, rope)
        if STAGE:
            _write_row(stage + i * 656, values, scales, rope)
    else:
        if STAGE:
            saved = tl.load(stage_slots + i).to(tl.int64)
            j = tl.arange(0, 1024)
            valid = (saved >= 0) & (saved < capacity) & (j < 656)
            data = tl.load(cache + saved * 656 + j, valid, other=0)
            tl.store(stage + i * 656 + j, data, j < 656)


@triton.jit
def _gather_unpack_kernel(cache, slots, out, capacity):
    i = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + i).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    dst = out + i * 576
    group = tl.arange(0, 4)
    col = tl.arange(0, 128)
    offsets = group[:, None] * 128 + col[None, :]
    rope_col = tl.arange(0, 64)
    if valid:
        base = cache + slot * 656
        codes = tl.load(base.to(tl.pointer_type(tl.float8e4nv)) + offsets).to(tl.float32)
        scales = tl.load((base + 512).to(tl.pointer_type(tl.float32)) + group)
        latent = (codes * scales[:, None]).to(tl.bfloat16)
        rope = tl.load((base + 528).to(tl.pointer_type(tl.bfloat16)) + rope_col)
        tl.store(dst + offsets, latent)
        tl.store(dst + 512 + rope_col, rope)
    else:
        tl.store(dst + offsets, tl.zeros((4, 128), dtype=tl.bfloat16))
        tl.store(dst + 512 + rope_col, tl.zeros((64,), dtype=tl.bfloat16))


@triton.jit
def _load_group(base, valid, GROUP: tl.constexpr, FP8: tl.constexpr):
    cols = GROUP * 128 + tl.arange(0, 128)
    if FP8:
        ptr = base.to(tl.pointer_type(tl.float8e4nv))
        scales = (base + 512).to(tl.pointer_type(tl.float32))
        scale = tl.load(scales + GROUP, valid, other=0.0)
    else:
        ptr = base
        scale = tl.full(valid.shape, 1.0, tl.float32)
    k = tl.load(ptr[:, None] + cols[None, :], valid[:, None], other=0.0,
                eviction_policy="evict_first")
    return k.to(tl.bfloat16), scale


@triton.jit
def _sparse_stage1(q_rope, q_abs, cache, indices, lengths, output, lse,
                   capacity, softmax_scale, H: tl.constexpr, TOPK: tl.constexpr,
                   FP8: tl.constexpr, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    h_mask = h < H
    split = tl.program_id(2)
    length = tl.maximum(0, tl.minimum(tl.load(lengths + n), TOPK))
    blocks = tl.cdiv(length, BLOCK_N)
    begin = blocks * split // SPLITS
    end = blocks * (split + 1) // SPLITS
    sm_scale_log2 = softmax_scale * 1.4426950408889634

    d = tl.arange(0, 128)
    r = tl.arange(0, 64)
    rows = n * H + h
    q = q_abs + rows[:, None] * 512 + d[None, :]
    q0 = tl.load(q, h_mask[:, None], other=0.0)
    q1 = tl.load(q + 128, h_mask[:, None], other=0.0)
    q2 = tl.load(q + 256, h_mask[:, None], other=0.0)
    q3 = tl.load(q + 384, h_mask[:, None], other=0.0)
    qr = tl.load(q_rope + rows[:, None] * 64 + r[None, :], h_mask[:, None], other=0.0)
    m = tl.full((16,), float("-inf"), tl.float32)
    denom = tl.zeros((16,), tl.float32)
    a0 = tl.zeros((16, 128), tl.float32)
    a1 = tl.zeros((16, 128), tl.float32)
    a2 = tl.zeros((16, 128), tl.float32)
    a3 = tl.zeros((16, 128), tl.float32)

    for block in range(begin, end):
        pos = block * BLOCK_N + tl.arange(0, BLOCK_N)
        slot = tl.load(indices + n * TOPK + pos, pos < length, other=-1).to(tl.int64)
        valid = (slot >= 0) & (slot < capacity)
        if FP8:
            base = cache + slot * 656
            rope = (base + 528).to(tl.pointer_type(tl.bfloat16))
        else:
            base = cache + slot * 576
            rope = base + 512
        kv0, s0 = _load_group(base, valid, 0, FP8)
        kv1, s1 = _load_group(base, valid, 1, FP8)
        kv2, s2 = _load_group(base, valid, 2, FP8)
        kv3, s3 = _load_group(base, valid, 3, FP8)
        kr = tl.load(rope[:, None] + r[None, :], valid[:, None], other=0.0,
                     eviction_policy="evict_first")
        scores = tl.dot(q0, tl.trans(kv0)) * s0[None, :]
        scores += tl.dot(q1, tl.trans(kv1)) * s1[None, :]
        scores += tl.dot(q2, tl.trans(kv2)) * s2[None, :]
        scores += tl.dot(q3, tl.trans(kv3)) * s3[None, :]
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = tl.where(valid[None, :], scores * sm_scale_log2, float("-inf"))
        m_next = tl.maximum(m, tl.max(scores, axis=1))
        # Keep -inf in the running maximum until the first nonempty tile.
        shift = tl.where(m_next == float("-inf"), 0.0, m_next)
        p = tl.exp2(scores - shift[:, None])
        alpha = tl.exp2(m - shift)
        denom = denom * alpha + tl.sum(p, axis=1)
        a0 = tl.dot((p * s0[None, :]).to(tl.bfloat16), kv0, acc=a0 * alpha[:, None])
        a1 = tl.dot((p * s1[None, :]).to(tl.bfloat16), kv1, acc=a1 * alpha[:, None])
        a2 = tl.dot((p * s2[None, :]).to(tl.bfloat16), kv2, acc=a2 * alpha[:, None])
        a3 = tl.dot((p * s3[None, :]).to(tl.bfloat16), kv3, acc=a3 * alpha[:, None])
        m = m_next

    safe = tl.where(denom > 0.0, denom, 1.0)
    inv = 1.0 / safe
    result = (n * SPLITS + split) * H + h
    tl.store(lse + result, m * 0.6931471805599453 + tl.log(safe), h_mask)
    out = output + result[:, None] * 512 + d[None, :]
    tl.store(out, a0 * inv[:, None], h_mask[:, None])
    tl.store(out + 128, a1 * inv[:, None], h_mask[:, None])
    tl.store(out + 256, a2 * inv[:, None], h_mask[:, None])
    tl.store(out + 384, a3 * inv[:, None], h_mask[:, None])


@triton.jit
def _merge(mid, mid_lse, output, lse, H: tl.constexpr, SPLITS: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    rows = (n * SPLITS + tl.arange(0, SPLITS)) * H + h
    logs = tl.load(mid_lse + rows)
    peak = tl.max(logs, axis=0)
    shift = tl.where(peak == float("-inf"), 0.0, peak)
    weights = tl.exp(logs - shift)
    total = tl.sum(weights, axis=0)
    safe = tl.where(total > 0.0, total, 1.0)
    d = tl.arange(0, 512)
    partial = tl.load(mid + rows[:, None] * 512 + d[None, :])
    acc = tl.sum(partial * weights[:, None], axis=0)
    tl.store(output + (n * H + h) * 512 + d, acc / safe)
    tl.store(lse + n * H + h, peak + tl.log(safe))


def _check(name, tensor, dtypes, shape, device=None):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype not in dtypes:
        raise ValueError(f"{name} must be a tensor with dtype in {dtypes}")
    if tensor.ndim != len(shape) or any(
        size is not None and actual != size for actual, size in zip(tensor.shape, shape)
    ):
        raise ValueError(f"{name} expected shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous() or (device is not None and tensor.device != device):
        raise ValueError(f"{name} must be contiguous and on the input device")
    if tensor.dtype == torch.uint8 and tensor.storage_offset() % 4:
        raise ValueError(f"{name} requires 4-byte alignment for FP32 scales")


def _capacity(cache, device, fp8):
    width, dtype = (656, torch.uint8) if fp8 else (576, torch.bfloat16)
    if not isinstance(cache, torch.Tensor) or cache.ndim not in (2, 3, 4):
        raise ValueError("kv_cache must be flat or paged")
    if cache.ndim >= 3 and not cache.shape[1]:
        raise ValueError("page size must be positive")
    if cache.ndim == 4 and cache.shape[2] != 1:
        raise ValueError("paged MLA kv_cache must have 1 KV head")
    _check("kv_cache", cache, (dtype,), (None,) * (cache.ndim - 1) + (width,), device)
    return cache.numel() // width


def _launch_pack(src, cache, slots, stage=None, stage_slots=None):
    _check("new_kv_bf16", src, (torch.bfloat16,), (None, 576))
    n = src.shape[0]
    device = src.device
    scatter = cache is not None
    if scatter:
        capacity = _capacity(cache, device, True)
        _check("kv_slots", slots, (torch.int32, torch.int64), (n,), device)
    else:
        capacity = n
        cache = src.new_empty((n, 656), dtype=torch.uint8)
    if stage is not None:
        _check("staging_u8", stage, (torch.uint8,), (n, 656), device)
        _check("stage_kv_slots", stage_slots, (torch.int32, torch.int64), (n,), device)
    if n:
        if not src.is_cuda:
            raise ValueError("packing requires CUDA tensors")
        with torch.cuda.device(device):
            _pack_kernel[(n,)](
                src, cache, slots, stage, stage_slots, capacity,
                SCATTER=scatter, STAGE=stage is not None, num_warps=4,
            )
    return cache


def pack_fp8_ds_mla(new_kv_bf16: torch.Tensor) -> torch.Tensor:
    """Pack each BF16 row into 512 E4M3 bytes, four FP32 scales and 64 BF16 RoPE values."""
    return _launch_pack(new_kv_bf16, None, None)


def append_mla_fp8_ds_mla(
    kv_store_u8: torch.Tensor, new_kv_bf16: torch.Tensor, kv_slots: torch.Tensor,
) -> None:
    """Pack into distinct physical slots, skipping negative destinations."""
    if kv_store_u8 is None:
        raise ValueError("kv_store_u8 is required")
    _launch_pack(new_kv_bf16, kv_store_u8, kv_slots)


def append_and_stage_mla_fp8_ds_mla(
    kv_store_u8: torch.Tensor,
    new_kv_bf16: torch.Tensor,
    kv_slots: torch.Tensor,
    staging_u8: torch.Tensor,
    stage_kv_slots: torch.Tensor,
) -> None:
    """Mirror live writes, copy previously committed frozen rows and zero padding.

    Live destinations must be distinct and disjoint from frozen source slots.
    """
    if kv_store_u8 is None or staging_u8 is None:
        raise ValueError("both kv_store_u8 and staging_u8 are required")
    _launch_pack(new_kv_bf16, kv_store_u8, kv_slots, staging_u8, stage_kv_slots)


def gather_unpack_fp8_ds_mla(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather packed fp8_ds_mla rows by flat physical slot and unpack to BF16 [..., 576].

    Slots outside [0, capacity) write zeros. Safe for CUDA graph replay with a
    preallocated output tensor.
    """
    if not isinstance(kv_cache, torch.Tensor):
        raise ValueError("kv_cache must be a tensor")
    device = kv_cache.device
    capacity = _capacity(kv_cache, device, True)
    if not isinstance(slots, torch.Tensor) or slots.ndim < 1:
        raise ValueError("slots must be a tensor with ndim >= 1")
    _check("slots", slots, (torch.int32, torch.int64), (None,) * slots.ndim, device)
    out_shape = (*slots.shape, 576)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    else:
        _check("out", out, (torch.bfloat16,), out_shape, device)
    n = slots.numel()
    if n:
        if not kv_cache.is_cuda:
            raise ValueError("gather_unpack_fp8_ds_mla requires CUDA tensors")
        with torch.cuda.device(device):
            _gather_unpack_kernel[(n,)](kv_cache, slots, out, capacity, num_warps=4)
    return out


def _num_splits(n, heads, topk, block_n):
    # Aim for two CTAs per SM, with at least one key tile per split.
    tiles = n * triton.cdiv(heads, 16)
    blocks = triton.cdiv(topk, block_n)
    splits = 1
    while tiles * splits < 220 and splits < 16 and splits * 2 <= blocks:
        splits *= 2
    return splits


def sm120_sparse_mla_forward(
    q_rope: torch.Tensor,
    q_abs: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_indices: torch.Tensor,
    valid_lengths: torch.Tensor,
    softmax_scale: float,
    *,
    kv_format: str = "fp8_ds_mla",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 latent values and natural-log FP32 normalizers per query head.

    Physical indices address flattened slots. Empty rows have zero latent
    values and a log normalizer of -inf.
    """
    if not isinstance(kv_format, str) or kv_format not in ("fp8_ds_mla", "bf16"):
        raise ValueError("kv_format must be 'fp8_ds_mla' or 'bf16'")
    if not isinstance(softmax_scale, float) or not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be a finite float")
    _check("q_abs", q_abs, (torch.bfloat16,), (None, 1, None, 512))
    n, _, heads, _ = q_abs.shape
    if heads <= 0:
        raise ValueError("head count must be positive")
    device = q_abs.device
    _check("q_rope", q_rope, (torch.bfloat16,), (n, 1, heads, 64), device)
    _check("physical_indices", physical_indices, (torch.int32,), (n, None), device)
    _check("valid_lengths", valid_lengths, (torch.int32,), (n,), device)
    fp8 = kv_format == "fp8_ds_mla"
    capacity = _capacity(kv_cache, device, fp8)
    if n and not q_abs.is_cuda:
        raise ValueError("sparse MLA requires CUDA tensors")
    out = torch.empty_like(q_abs)
    lse = q_abs.new_empty((n, heads), dtype=torch.float32)
    if not n:
        return out, lse
    topk = physical_indices.shape[1]
    block_n = 32
    splits = _num_splits(n, heads, topk, block_n)
    mid, logs = out, lse
    if splits > 1:
        mid = lse.new_empty((n, splits, heads, 512))
        logs = lse.new_empty((n, splits, heads))
    with torch.cuda.device(device):
        _sparse_stage1[(n, triton.cdiv(heads, 16), splits)](
            q_rope, q_abs, kv_cache, physical_indices, valid_lengths, mid, logs,
            capacity, softmax_scale, H=heads, TOPK=topk, FP8=fp8,
            SPLITS=splits, BLOCK_N=block_n, num_warps=4, num_stages=1,
        )
        if splits > 1:
            _merge[(n, heads)](mid, logs, out, lse, H=heads, SPLITS=splits)
    return out, lse
