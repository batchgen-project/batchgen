"""Split-KV paged MLA decode with sixteen heads per tile."""

import math

import torch
import triton
import triton.language as tl

@triton.jit
def _mla_h8_decode_stage1(
    q_nope_ptr, q_rope_ptr, kv_ptr, pt_ptr, seqlens_ptr, mid_o_ptr, mid_lse_ptr, sm_scale,
    stride_qb, stride_qh, stride_qdn,
    stride_qrb, stride_qrh, stride_qdr,
    stride_kvp, stride_kvt, stride_kvk,
    stride_ptb, stride_ptm,
    stride_mob, stride_mos, stride_moh, stride_mod,
    stride_lb, stride_ls, stride_lh,
    H: tl.constexpr, D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    PAGE_ALIGNED: tl.constexpr = PAGE_SIZE % BLOCK_N == 0
    sm_scale_log2 = sm_scale * 1.4426950408889634
    b = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    seqlen = tl.load(seqlens_ptr + b)
    num_blocks = tl.cdiv(seqlen, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_blocks)

    h_offs = tl.program_id(2) * 16 + tl.arange(0, 16)
    h_mask = h_offs < H
    d0 = 0 + tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)
    d_rope = tl.arange(0, D_ROPE)

    q0 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d0[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d1[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d2[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d3[None, :], mask=h_mask[:, None], other=0.0)
    q_rp = tl.load(q_rope_ptr + b * stride_qrb + h_offs[:, None] * stride_qrh + d_rope[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    a0 = tl.zeros((16, 128), dtype=tl.float32)
    a1 = tl.zeros((16, 128), dtype=tl.float32)
    a2 = tl.zeros((16, 128), dtype=tl.float32)
    a3 = tl.zeros((16, 128), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    for blk in range(b_start, b_end):
        tok_start = blk * BLOCK_N
        tok_pos = tok_start + n_offs
        n_mask = tok_pos < seqlen
        if PAGE_ALIGNED:
            # blk < ceil(seqlen / BLOCK_N), so tok_start is a valid token.
            # Aligned blocks cannot cross a page; tail KV loads stay masked.
            phys_p = tl.load(
                pt_ptr + b * stride_ptb + (tok_start // PAGE_SIZE) * stride_ptm,
            ).to(tl.int64)
            in_page = (tok_start % PAGE_SIZE) + n_offs
            kv_base = kv_ptr + phys_p * stride_kvp + in_page[:, None] * stride_kvt
        else:
            p_idx = tok_pos // PAGE_SIZE
            in_page = tok_pos % PAGE_SIZE
            phys_p = tl.load(
                pt_ptr + b * stride_ptb + p_idx * stride_ptm, mask=n_mask, other=0,
            ).to(tl.int64)
            kv_base = kv_ptr + phys_p[:, None] * stride_kvp + in_page[:, None] * stride_kvt
        kv0 = tl.load(kv_base + d0[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv1 = tl.load(kv_base + d1[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv2 = tl.load(kv_base + d2[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv3 = tl.load(kv_base + d3[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        k_rp = tl.load(kv_base + D_NOPE + d_rope[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")

        qk = tl.dot(q0, tl.trans(kv0))
        qk = tl.dot(q1, tl.trans(kv1), acc=qk)
        qk = tl.dot(q2, tl.trans(kv2), acc=qk)
        qk = tl.dot(q3, tl.trans(kv3), acc=qk)
        qk = tl.dot(q_rp, tl.trans(k_rp), acc=qk)
        qk = tl.where(n_mask[None, :], qk * sm_scale_log2, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(kv0.dtype)
        a0 = tl.dot(p_bf16, kv0, acc=a0 * alpha[:, None])
        a1 = tl.dot(p_bf16, kv1, acc=a1 * alpha[:, None])
        a2 = tl.dot(p_bf16, kv2, acc=a2 * alpha[:, None])
        a3 = tl.dot(p_bf16, kv3, acc=a3 * alpha[:, None])
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), float("-inf"))
    mo_base = mid_o_ptr + b * stride_mob + split_id.to(tl.int64) * stride_mos
    tl.store(mo_base + h_offs[:, None] * stride_moh + d0[None, :], a0 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d1[None, :], a1 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d2[None, :], a2 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d3[None, :], a3 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mid_lse_ptr + b * stride_lb + split_id.to(tl.int64) * stride_ls + h_offs, lse, mask=h_mask)


@triton.jit
def _mla_h8_decode_stage2(
    mid_o_ptr, mid_lse_ptr, out_ptr, lse_ptr,
    stride_mob, stride_mos, stride_moh, stride_mod,
    stride_lb, stride_ls, stride_lh,
    stride_ob, stride_o1, stride_oh, stride_od,
    stride_olb, stride_olh,
    H: tl.constexpr, D_NOPE: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, D_NOPE)
    s_offs = tl.arange(0, NUM_SPLITS)
    lses = tl.load(mid_lse_ptr + b * stride_lb + s_offs * stride_ls + h * stride_lh)
    m_max = tl.max(lses, axis=0)
    safe_m = tl.where(m_max > float("-inf"), m_max, 0.0)
    w = tl.where(lses > float("-inf"), tl.exp(lses - safe_m), 0.0)
    sum_w = tl.sum(w, axis=0)
    safe_sum_w = tl.where(sum_w > 0.0, sum_w, 1.0)
    lse_out = tl.where(sum_w > 0.0, safe_m + tl.log(safe_sum_w), float("-inf"))
    acc = tl.zeros((D_NOPE,), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        l_s = tl.load(mid_lse_ptr + b * stride_lb + s * stride_ls + h * stride_lh)
        scale_s = tl.exp(l_s - safe_m) / safe_sum_w
        acc += tl.load(mid_o_ptr + b * stride_mob + s * stride_mos + h * stride_moh + d) * scale_s

    out_val = tl.where(sum_w > 0.0, acc, 0.0)
    if h < H:
        tl.store(out_ptr + b * stride_ob + h * stride_oh + d, out_val.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + b * stride_olb + h * stride_olh, lse_out)


def triton_mla_h8_decode(q_nope, q_rope, blocked_k, block_table, cache_seqlens, softmax_scale, *, num_splits=None):
    """HY4-A49B entry point for up to sixteen local heads."""
    if q_nope.ndim not in (3, 4) or not 1 <= q_nope.shape[-2] <= 16:
        raise ValueError("MLA decode requires between 1 and 16 local heads")
    return triton_mla_paged_decode(
        q_nope, q_rope, blocked_k, block_table, cache_seqlens, softmax_scale,
        num_splits=num_splits,
    )


def triton_mla_paged_decode(
    q_nope, q_rope, blocked_k, block_table, cache_seqlens, softmax_scale, *, num_splits=None,
):
    """Split-KV decode for any positive number of local heads.
    Accepts q_nope [B, H, 512] or [B, 1, H, 512], q_rope [B, H, 64] or [B, 1, H, 64],
    blocked_k [num_pages, page_size, 576] or [num_pages, page_size, 1, 576] (bf16),
    block_table [B, max_num_blocks] (int32), cache_seqlens [B] (int32), softmax_scale (float).
    Returns (out [B, 1, H, 512] bf16, lse [B, H, 1] fp32).
    """
    if q_nope.ndim == 4 and q_nope.shape[1] == 1:
        q_nope = q_nope.squeeze(1)
    if q_rope.ndim == 4 and q_rope.shape[1] == 1:
        q_rope = q_rope.squeeze(1)
    if blocked_k.ndim == 4:
        blocked_k = blocked_k.squeeze(2)
    if any(t.ndim != 3 or t.stride(-1) != 1 for t in (q_nope, q_rope, blocked_k)):
        raise ValueError("Expected MLA queries and cache with dense last dimension")
    B, H, D_NOPE = q_nope.shape
    D_ROPE = q_rope.shape[-1]
    PAGE_SIZE = blocked_k.shape[1]
    if (H < 1 or D_NOPE != 512 or q_rope.shape != (B, H, 64)
            or blocked_k.shape[-1] != 576 or PAGE_SIZE <= 0 or not blocked_k.shape[0]
            or block_table.ndim != 2 or block_table.shape[0] != B or not block_table.shape[1]
            or cache_seqlens.shape != (B,) or cache_seqlens.stride(0) != 1):
        raise ValueError("Incompatible paged MLA tensor shapes or sequence strides")
    if block_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32:
        raise ValueError("Paged MLA requires int32 page table and sequence lengths")
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)) or not math.isfinite(softmax_scale):
        raise ValueError("Expected finite softmax_scale")
    tensors = (q_nope, q_rope, blocked_k, block_table, cache_seqlens)
    if any(t.dtype != torch.bfloat16 for t in (q_nope, q_rope, blocked_k)):
        raise ValueError("MLA decode requires BF16 queries and KV cache")

    if num_splits is None:
        if B <= 4:
            num_splits = 16
        elif B <= 16:
            num_splits = 8
        elif B <= 96:
            num_splits = 4
        else:
            num_splits = 2
    if type(num_splits) is not int or num_splits < 1 or num_splits & (num_splits - 1):
        raise ValueError("num_splits must be a positive power of two")

    device = q_nope.device
    if any(t.device != device for t in tensors) or (B and not q_nope.is_cuda):
        raise ValueError("Paged MLA tensors must share a CUDA device")
    if not B:
        return q_nope.unsqueeze(1), q_nope.new_empty((0, H, 1), dtype=torch.float32)
    mid_o = torch.empty((B, num_splits, H, D_NOPE), dtype=torch.float32, device=device)
    mid_lse = torch.empty((B, num_splits, H), dtype=torch.float32, device=device)

    BLOCK_N = 32
    grid_stage1 = (B, num_splits, triton.cdiv(H, 16))
    _mla_h8_decode_stage1[grid_stage1](
        q_nope, q_rope, blocked_k, block_table, cache_seqlens, mid_o, mid_lse, float(softmax_scale),
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_rope.stride(0), q_rope.stride(1), q_rope.stride(2),
        blocked_k.stride(0), blocked_k.stride(1), blocked_k.stride(2),
        block_table.stride(0), block_table.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, PAGE_SIZE=PAGE_SIZE, NUM_SPLITS=num_splits, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=3 if BLOCK_N == 32 else 2,
    )

    out = torch.empty((B, 1, H, D_NOPE), dtype=q_nope.dtype, device=device)
    lse = torch.empty((B, H, 1), dtype=torch.float32, device=device)

    grid_stage2 = (B, H)
    _mla_h8_decode_stage2[grid_stage2](
        mid_o, mid_lse, out, lse,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse.stride(0), lse.stride(1),
        H=H, D_NOPE=D_NOPE, NUM_SPLITS=num_splits,
        num_warps=4, num_stages=1,
    )

    return out, lse


@triton.jit
def _mla_h8_sparse_decode_stage1(
    q_nope_ptr, q_rope_ptr, kv_flat_ptr, phys_ptr, vlen_ptr, mid_o_ptr, mid_lse_ptr, sm_scale,
    stride_qb, stride_qh,
    stride_qrb, stride_qrh,
    stride_kvt,
    stride_pb,
    stride_mob, stride_mos, stride_moh,
    stride_lb, stride_ls,
    H: tl.constexpr, D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    sm_scale_log2 = sm_scale * 1.4426950408889634
    b = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    vlen = tl.load(vlen_ptr + b)
    num_blocks = tl.cdiv(vlen, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_blocks)

    h_offs = tl.arange(0, 16)
    h_mask = h_offs < H
    d0 = 0 + tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)
    d_rope = tl.arange(0, D_ROPE)

    q0 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d0[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d1[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d2[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_nope_ptr + b * stride_qb + h_offs[:, None] * stride_qh + d3[None, :], mask=h_mask[:, None], other=0.0)
    q_rp = tl.load(q_rope_ptr + b * stride_qrb + h_offs[:, None] * stride_qrh + d_rope[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    a0 = tl.zeros((16, 128), dtype=tl.float32)
    a1 = tl.zeros((16, 128), dtype=tl.float32)
    a2 = tl.zeros((16, 128), dtype=tl.float32)
    a3 = tl.zeros((16, 128), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    for blk in range(b_start, b_end):
        tok_start = blk * BLOCK_N
        n_mask = (tok_start + n_offs) < vlen
        pids = tl.load(phys_ptr + b * stride_pb + tok_start + n_offs, mask=n_mask, other=0).to(tl.int64)
        kv_base = kv_flat_ptr + pids[:, None] * stride_kvt
        kv0 = tl.load(kv_base + d0[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv1 = tl.load(kv_base + d1[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv2 = tl.load(kv_base + d2[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        kv3 = tl.load(kv_base + d3[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        k_rp = tl.load(kv_base + D_NOPE + d_rope[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")

        qk = tl.dot(q0, tl.trans(kv0))
        qk = tl.dot(q1, tl.trans(kv1), acc=qk)
        qk = tl.dot(q2, tl.trans(kv2), acc=qk)
        qk = tl.dot(q3, tl.trans(kv3), acc=qk)
        qk = tl.dot(q_rp, tl.trans(k_rp), acc=qk)
        qk = tl.where(n_mask[None, :], qk * sm_scale_log2, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(kv0.dtype)
        a0 = tl.dot(p_bf16, kv0, acc=a0 * alpha[:, None])
        a1 = tl.dot(p_bf16, kv1, acc=a1 * alpha[:, None])
        a2 = tl.dot(p_bf16, kv2, acc=a2 * alpha[:, None])
        a3 = tl.dot(p_bf16, kv3, acc=a3 * alpha[:, None])
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), float("-inf"))
    mo_base = mid_o_ptr + b * stride_mob + split_id.to(tl.int64) * stride_mos
    tl.store(mo_base + h_offs[:, None] * stride_moh + d0[None, :], a0 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d1[None, :], a1 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d2[None, :], a2 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + h_offs[:, None] * stride_moh + d3[None, :], a3 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mid_lse_ptr + b * stride_lb + split_id.to(tl.int64) * stride_ls + h_offs, lse, mask=h_mask)


def triton_mla_h8_sparse_decode(
    q_nope,
    q_rope,
    blocked_k,
    physical_indices,
    valid_lengths,
    softmax_scale,
    *,
    num_splits=None,
):
    """Split-KV Triton sparse MLA decode over flat physical token indices for H <= 16."""
    if q_nope.ndim == 4 and q_nope.shape[1] == 1:
        q_nope = q_nope.squeeze(1)
    if q_rope.ndim == 4 and q_rope.shape[1] == 1:
        q_rope = q_rope.squeeze(1)
    if blocked_k.ndim == 4:
        if blocked_k.shape[2] != 1:
            raise ValueError(f"Expected blocked_k dim2 to be 1, got {blocked_k.shape}")
        blocked_k = blocked_k.squeeze(2)
    assert q_nope.stride(-1) == 1 and q_rope.stride(-1) == 1
    B, H, D_NOPE = q_nope.shape
    D_ROPE = q_rope.shape[-1]
    if not 1 <= H <= 16 or D_NOPE != 512 or D_ROPE != 64:
        raise ValueError("Sparse MLA decode requires 1 <= H <= 16, D_NOPE=512, D_ROPE=64")
    if (q_rope.shape != (B, H, 64) or blocked_k.ndim != 3 or blocked_k.shape[-1] != 576
            or physical_indices.ndim != 2 or physical_indices.shape[0] != B
            or valid_lengths.shape != (B,) or valid_lengths.stride(0) != 1):
        raise ValueError("Incompatible sparse MLA tensor shapes or sequence strides")
    tensors = (q_nope, q_rope, blocked_k, physical_indices, valid_lengths)
    if any(not t.is_cuda or t.device != q_nope.device for t in tensors):
        raise ValueError("Sparse MLA tensors must share a CUDA device")
    if any(t.dtype != torch.bfloat16 for t in (q_nope, q_rope, blocked_k)):
        raise ValueError("Sparse MLA decode requires BF16 queries and KV cache")
    kv_flat = blocked_k.reshape(-1, D_NOPE + D_ROPE)
    assert kv_flat.stride(-1) == 1 and physical_indices.stride(-1) == 1
    if num_splits is None:
        num_splits = 16 if B <= 8 else 8
    if num_splits < 1 or num_splits & (num_splits - 1):
        raise ValueError("num_splits must be a positive power of two")
    device = q_nope.device
    mid_o = torch.empty((B, num_splits, H, D_NOPE), dtype=torch.float32, device=device)
    mid_lse = torch.empty((B, num_splits, H), dtype=torch.float32, device=device)
    _mla_h8_sparse_decode_stage1[(B, num_splits)](
        q_nope, q_rope, kv_flat, physical_indices, valid_lengths, mid_o, mid_lse, float(softmax_scale),
        q_nope.stride(0), q_nope.stride(1),
        q_rope.stride(0), q_rope.stride(1),
        kv_flat.stride(0),
        physical_indices.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, NUM_SPLITS=num_splits, BLOCK_N=32,
        num_warps=4, num_stages=2,
    )
    out = torch.empty((B, 1, H, D_NOPE), dtype=q_nope.dtype, device=device)
    lse = torch.empty((B, H, 1), dtype=torch.float32, device=device)
    _mla_h8_decode_stage2[(B, H)](
        mid_o, mid_lse, out, lse,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse.stride(0), lse.stride(1),
        H=H, D_NOPE=D_NOPE, NUM_SPLITS=num_splits,
        num_warps=4, num_stages=1,
    )
    return out, lse
