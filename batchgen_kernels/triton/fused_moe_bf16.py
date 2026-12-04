"""BF16 fused MoE (grouped GEMM) — Triton port of the classic vLLM fused_moe.

Structure (per MoE block, all on GPU, CUDA-graph safe — no host syncs):
  1. moe_align_block_size: sort (token, expert-slot) pairs by expert, pad each
     expert's segment to BLOCK_M (torch impl: bincount/cumsum/stable-argsort —
     graph-capturable; can be upgraded to the CUDA align kernel later).
  2. stage1 grouped GEMM: C1 = x @ W13[e]^T for each token's expert e
     (W13 = [gate; up] packed (E, 2N, K)).
  3. silu_and_mul: y = silu(C1[:, :N]) * C1[:, N:] (fp32 internally).
  4. stage2 grouped GEMM: C3 = y @ W2[e]^T (W2 = down (E, H, N)).
  5. weighted reduce over top-k via the production
     batchgen_kernels.triton.moe_weighted_sum kernel.

vs vLLM's kernel: BF16-only (no quant/bias/LoRA/TMA paths), top_k is a runtime
arg, and routed-weight multiply is deferred to moe_weighted_sum.

Usage:
    from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16
    out = fused_moe_bf16(x, w13, w2, topk_weights, topk_ids)
"""

import torch
import triton
import triton.language as tl

from batchgen_kernels.triton.moe_weighted_sum import moe_weighted_sum_triton

# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
_CONFIG_LARGE = (64, 64, 32, 8, 4, 3)
_CONFIG_MED = (32, 128, 128, 8, 8, 3)
_CONFIG_SMALL = (16, 128, 128, 8, 8, 3)
_ALIGN_TRITON_MAX_EXPERTS = 32
_ALIGN_TRITON_MAX_SLOTS = 8192


@triton.jit
def _moe_align_block_size_small_kernel(
    topk_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    numel,
    max_padded,
    max_blocks,
    num_experts: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Single-CTA zero-atomic moe_align_block_size for resident-EP decode."""
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < num_experts

    # Pass 1: count valid slots per local expert in registers.
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    t_base = 0
    while t_base < numel:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = (
            (eids[None, :] == e_offs[:, None])
            & e_mask[:, None]
            & t_mask[None, :]
        )
        counts += tl.sum(match.to(tl.int32), axis=1)
        t_base += BLOCK_T

    padded = ((counts + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    padded = tl.where(e_mask, padded, 0)
    padded_ends = tl.cumsum(padded, axis=0)
    padded_offsets = padded_ends - padded
    total_padded = tl.sum(padded, axis=0)
    tl.store(num_tokens_post_padded_ptr, total_padded)

    # Fill expert_ids per BLOCK_SIZE segment (equivalent to searchsorted right=True).
    b_base = 0
    while b_base < max_blocks:
        b_offs = b_base + tl.arange(0, BLOCK_T)
        b_mask = b_offs < max_blocks
        b_starts = b_offs * BLOCK_SIZE
        ge = (padded_ends[:, None] <= b_starts[None, :]) & e_mask[:, None]
        e_for_b = tl.sum(ge.to(tl.int32), axis=0)
        tl.store(expert_ids_ptr + b_offs, e_for_b, mask=b_mask)
        b_base += BLOCK_T

    # Initialize padded sentinel slots to numel.
    s_base = 0
    while s_base < max_padded:
        s_offs = s_base + tl.arange(0, BLOCK_T)
        tl.store(sorted_ids_ptr + s_offs, numel, mask=s_offs < max_padded)
        s_base += BLOCK_T

    # Pass 2: deterministic stable scatter in slot order without atomics.
    cur_offsets = padded_offsets
    t_base = 0
    while t_base < numel:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = (
            (eids[None, :] == e_offs[:, None])
            & e_mask[:, None]
            & t_mask[None, :]
        ).to(tl.int32)
        rank_in_chunk = tl.cumsum(match, axis=1) - 1
        dest_2d = cur_offsets[:, None] + rank_in_chunk
        dest_1d = tl.sum(dest_2d * match, axis=0)
        valid_t = (eids >= 0) & (eids < num_experts) & t_mask
        tl.store(sorted_ids_ptr + dest_1d, t_offs.to(tl.int32), mask=valid_t)
        cur_offsets += tl.sum(match, axis=1)
        t_base += BLOCK_T


@triton.jit
def _fused_moe_gemm(
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    top_k,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Grouped GEMM: C[token_slot] = A[token_slot // top_k] @ B[expert]^T.

    A: (num_tokens_a, K); B: (E, N, K); C: (EM_padded_rows, N) addressed by
    sorted token-slot ids. Token slots >= num_valid_tokens are padding.
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        (offs_token[:, None] // top_k) * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            k_rem = K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < k_rem),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    acc = accumulator.to(c_ptr.dtype.element_ty)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _silu_and_mul_kernel(
    x_ptr,
    y_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    num_valid_tokens,
    stride_xm,
    stride_ym,
    BLOCK_N: tl.constexpr,
    CLAMP_SWIGLU: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
):
    """y[slot] = silu(x[slot, :N]) * x[slot, N:] (fp32 internally) over active sorted slots."""
    pid_m = tl.program_id(0)
    num_post = tl.load(num_tokens_post_padded_ptr)
    if pid_m >= num_post:
        return
    tok_slot = tl.load(sorted_token_ids_ptr + pid_m).to(tl.int64)
    if tok_slot >= num_valid_tokens:
        return
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    g = tl.load(x_ptr + tok_slot * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + tok_slot * stride_xm + N + offs, mask=mask, other=0.0).to(tl.float32)
    if CLAMP_SWIGLU:
        g = tl.minimum(g, SWIGLU_LIMIT)
        u = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    y = g / (1.0 + tl.exp(-g)) * u
    tl.store(y_ptr + tok_slot * stride_ym + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def moe_align_block_size(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort active token-slots by expert and pad segments to block_size (GPU-only).

    Slots whose expert id is outside ``[0, num_experts)`` (e.g. ``-1`` for
    non-local experts under resident EP) are skipped so they consume zero
    grouped-GEMM blocks.

    Args:
        topk_ids: (M, top_k) expert indices per token (``-1`` or out-of-range
            entries are ignored).
        block_size: GEMM M-tile the segments are padded to.
        num_experts: total routed experts E.

    Returns:
        sorted_token_ids: (max_padded,) int32 token-slot ids (slot =
            token_row * top_k + k), padded slots filled with numel.
        expert_ids: (max_blocks,) int32 expert per BLOCK_M segment.
        num_tokens_post_padded: (1,) int32 total padded slots.
    """
    device = topk_ids.device
    flat = topk_ids.reshape(-1)
    numel = flat.numel()
    max_padded = numel + (num_experts + 1) * (block_size - 1)
    max_blocks = triton.cdiv(max_padded, block_size)

    if (
        topk_ids.is_cuda
        and num_experts > 0
        and num_experts <= _ALIGN_TRITON_MAX_EXPERTS
        and numel <= _ALIGN_TRITON_MAX_SLOTS
    ):
        flat_c = flat.contiguous()
        sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
        expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=device)
        num_tokens_post_padded = torch.empty((1,), dtype=torch.int32, device=device)
        block_e = max(2, triton.next_power_of_2(num_experts))
        block_t = 256
        _moe_align_block_size_small_kernel[(1,)](
            flat_c,
            sorted_ids,
            expert_ids,
            num_tokens_post_padded,
            numel,
            max_padded,
            max_blocks,
            num_experts=num_experts,
            BLOCK_SIZE=block_size,
            BLOCK_E=block_e,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return sorted_ids, expert_ids, num_tokens_post_padded

    flat = flat.to(torch.int64)

    valid = (flat >= 0) & (flat < num_experts)
    bucket = torch.where(valid, flat, torch.full_like(flat, num_experts))
    # scatter_add_ avoids torch.bincount's GPU->CPU sync and is CUDA-graph-capturable.
    counts_all = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
    counts_all.scatter_add_(0, bucket, torch.ones_like(bucket))
    counts = counts_all[:num_experts]
    padded = (counts + (block_size - 1)).div(block_size, rounding_mode="floor") * block_size
    padded_ends = torch.cumsum(padded, 0)
    padded_offsets = padded_ends - padded
    counts_ends = torch.cumsum(counts_all, 0)
    counts_offsets = counts_ends - counts_all

    order = torch.argsort(bucket, stable=True)
    sorted_buckets = bucket[order]
    rank = torch.arange(numel, device=device) - counts_offsets[sorted_buckets]

    # Extra trailing sink slot absorbs invalid (bucket == num_experts) entries
    # without host sync or dynamic slicing.
    sorted_buf = torch.full((max_padded + 1,), numel, dtype=torch.int32, device=device)
    is_valid_sorted = sorted_buckets < num_experts
    clamped_experts = torch.where(
        is_valid_sorted, sorted_buckets, torch.zeros_like(sorted_buckets)
    )
    dest = torch.where(
        is_valid_sorted,
        padded_offsets[clamped_experts] + rank,
        torch.full_like(rank, max_padded),
    )
    sorted_buf[dest] = order.to(torch.int32)
    sorted_ids = sorted_buf[:max_padded]

    block_starts = torch.arange(max_blocks, device=device) * block_size
    expert_ids = torch.searchsorted(padded_ends, block_starts, right=True).to(torch.int32)
    num_tokens_post_padded = padded_ends[-1].to(torch.int32).reshape(1)
    return sorted_ids, expert_ids, num_tokens_post_padded


def _pick_config(m_slots: int, num_experts: int = 256):
    if num_experts <= 16 and 2048 < m_slots <= 4096:
        return _CONFIG_MED
    if m_slots <= 1024 or (num_experts <= 16 and m_slots <= 2048):
        return _CONFIG_SMALL
    return _CONFIG_LARGE


def _stage_gemm(a, b, c, sorted_ids, expert_ids, num_post, top_k, num_valid, config):
    E, N, K = b.shape
    BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, warps, stages = config
    EM = sorted_ids.numel()
    grid = (triton.cdiv(EM, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _fused_moe_gemm[grid](
        a,
        b,
        c,
        sorted_ids,
        expert_ids,
        num_post,
        N,
        K,
        EM,
        num_valid,
        top_k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_M,
        EVEN_K=(K % BLOCK_K == 0),
        num_warps=warps,
        num_stages=stages,
    )


_MAX_CHUNK_TOKENS = 4096


def _fused_moe_bf16_chunk(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float | None,
) -> torch.Tensor:
    M = x.shape[0]
    E, N2, _ = w13.shape
    N = N2 // 2
    H = w2.shape[1]
    top_k = topk_ids.shape[1]

    config = _pick_config(M * top_k, E)
    block_m = config[0]
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_m, E)

    c1 = torch.empty((M * top_k, 2 * N), device=x.device, dtype=x.dtype)
    _stage_gemm(x, w13, c1, sorted_ids, expert_ids, num_post, top_k, M * top_k, config)

    c2 = torch.empty((M * top_k, N), device=x.device, dtype=x.dtype)
    grid_act = (sorted_ids.numel(), triton.cdiv(N, 1024))
    _silu_and_mul_kernel[grid_act](
        c1,
        c2,
        sorted_ids,
        num_post,
        N,
        M * top_k,
        c1.stride(0),
        c2.stride(0),
        BLOCK_N=1024,
        CLAMP_SWIGLU=(swiglu_limit is not None),
        SWIGLU_LIMIT=(float(swiglu_limit) if swiglu_limit is not None else 0.0),
        num_warps=4,
    )
    del c1

    c3 = torch.empty((M * top_k, H), device=x.device, dtype=x.dtype)
    _stage_gemm(c2, w2, c3, sorted_ids, expert_ids, num_post, 1, M * top_k, config)
    del c2

    out = moe_weighted_sum_triton(
        c3.view(M, top_k, H), topk_weights.to(torch.float32)
    )
    del c3
    return out.to(x.dtype)


def fused_moe_bf16(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Fused BF16 MoE forward.

    Args:
        x: (M, K) bf16/fp16/fp32 hidden states.
        w13: (E, 2N, K) packed [gate; up] expert weights (gate first).
        w2: (E, H, N) down-projection expert weights.
        topk_weights: (M, top_k) fp32 routing weights (already renormalized
            and scaled, as produced by KimiMoEGate / HyV4MoEGate).
        topk_ids: (M, top_k) expert indices; entries outside ``[0, E)`` (e.g.
            ``-1``) are skipped and their ``topk_weights`` must be 0.
        swiglu_limit: optional HY4 clamped-SwiGLU bound (gate clamped to
            ``<= limit``, up clamped to ``[-limit, limit]`` in fp32).

    Returns:
        (M, H) tensor in x.dtype: sum_k topk_weights[m, k] * expert(x[m]).
    """
    assert x.dim() == 2 and w13.dim() == 3 and w2.dim() == 3
    M, K = x.shape
    E, N2, _ = w13.shape
    N = N2 // 2
    H = w2.shape[1]
    assert w13.shape[2] == K and w2.shape[2] == N and w2.shape[0] == E
    if swiglu_limit is not None and swiglu_limit <= 0:
        raise ValueError(f"swiglu_limit must be positive, got {swiglu_limit!r}")
    if M <= _MAX_CHUNK_TOKENS:
        return _fused_moe_bf16_chunk(
            x, w13, w2, topk_weights, topk_ids, swiglu_limit=swiglu_limit
        )
    out = torch.empty((M, H), device=x.device, dtype=x.dtype)
    for start in range(0, M, _MAX_CHUNK_TOKENS):
        end = min(start + _MAX_CHUNK_TOKENS, M)
        out[start:end].copy_(
            _fused_moe_bf16_chunk(
                x[start:end],
                w13,
                w2,
                topk_weights[start:end],
                topk_ids[start:end],
                swiglu_limit=swiglu_limit,
            )
        )
    return out
