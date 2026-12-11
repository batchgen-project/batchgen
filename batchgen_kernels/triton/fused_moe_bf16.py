"""BF16 fused MoE (grouped GEMM) — Triton port of the classic vLLM fused_moe.

Structure (per MoE block, all on GPU, CUDA-graph safe — no host syncs):
  1. Align (token, expert-slot) pairs by expert and pad to BLOCK_M. The compact
     resident path assigns hot/cold experts to concurrent BM64/BM16 TMA tiles
     on Hopper+, or uses single-stream BM16 tiles for other eligible shapes.
  2. stage1 grouped GEMM: C1 = x @ W13[e]^T for each token's expert e
     (W13 = [gate; up] packed (E, 2N, K)).
  3. silu_and_mul: y = silu(C1[:, :N]) * C1[:, N:] (fp32 internally).
  4. stage2 grouped GEMM: C3 = y @ W2[e]^T (W2 = down (E, H, N)).
  5. weighted reduce over top-k via the production
     batchgen_kernels.triton.moe_weighted_sum kernel.

vs vLLM's kernel: BF16-only (no quant/bias/LoRA paths), top_k is a runtime
arg, and routed-weight multiply is deferred to moe_weighted_sum.

Usage:
    from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16
    out = fused_moe_bf16(x, w13, w2, topk_weights, topk_ids)
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from batchgen_kernels.triton.moe_weighted_sum import moe_weighted_sum_triton

# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
_CONFIG_LARGE = (64, 64, 32, 8, 4, 3)
_CONFIG_SMALL = (16, 128, 128, 8, 8, 3)
_ALIGN_TRITON_MAX_EXPERTS = 64
_ALIGN_TRITON_MAX_SLOTS = 8192
# Single-CTA alignment kernels hold [BLOCK_E, BLOCK_T] int32 match/rank tiles in
# registers; above 32 experts the slot stride shrinks so one tile stays at or
# below 16384 elements (BLOCK_E=64 -> BLOCK_T<=256).
_ALIGN_WIDE_TILE_ELEMS = 16384
_DUAL_TILE_HOT_THRESH = 33
_DUAL_TILE_MIN_TOKENS = 257
_MOE_AUX_RESOURCES: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]] = {}
logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _warn_nonpersistent(reason: str) -> None:
    logger.warning("fused_moe_bf16 uses the non-persistent path: %s", reason)


def _align_launch(block_e: int, numel: int, narrow: tuple[int, int]) -> tuple[int, int]:
    """(BLOCK_T, num_warps) for a single-CTA alignment kernel.

    ``narrow`` is the kernel's schedule tuned for ``BLOCK_E <= 32``. Wider expert
    tiles (``E_local`` 33..64) use a 256/128-slot stride so the per-iteration
    ``[BLOCK_E, BLOCK_T]`` match and rank tiles stay within
    ``_ALIGN_WIDE_TILE_ELEMS``; the loops are stride-agnostic for any numel.
    """
    if block_e <= 32:
        return narrow
    block_t, warps = (256, 8) if numel > 256 else (128, 4)
    if block_e * block_t > _ALIGN_WIDE_TILE_ELEMS:
        raise ValueError(f"Alignment tile {block_e}x{block_t} exceeds {_ALIGN_WIDE_TILE_ELEMS} elements")
    return block_t, warps


@lru_cache(maxsize=1)
def _get_tensor_descriptor_cls():
    """Resolve optional TMA support lazily, including a cached availability miss."""
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor
    except ImportError:
        logger.warning("fused_moe_bf16 uses single-stream tiles: TensorDescriptor unavailable")
        return None
    return TensorDescriptor


@lru_cache(maxsize=None)
def _has_hopper_tma(device: torch.device) -> bool:
    supported = torch.cuda.get_device_capability(device)[0] >= 9
    if not supported:
        logger.warning("fused_moe_bf16 uses single-stream tiles: Hopper TMA requires SM90+")
    return supported


def _get_moe_aux_resources(device: torch.device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _MOE_AUX_RESOURCES:
        with torch.cuda.device(index):
            _MOE_AUX_RESOURCES[index] = (
                torch.cuda.Stream(device=index), torch.cuda.Event(), torch.cuda.Event(),
            )
    return _MOE_AUX_RESOURCES[index]


@triton.jit
def _align_dual_tile_kernel(
    topk_ids_ptr, sorted64_ptr, sorted16_ptr, exp64_ptr, exp16_ptr,
    num_post64_ptr, num_post16_ptr, dst_pos_ptr, numel,
    E: tl.constexpr, HOT_THRESH: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """Give each expert one owner: BM64 for hot experts, BM16 for cold ones."""
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for t_base in range(0, numel, BLOCK_T):
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = (eids[None, :] == e_offs[:, None]) & e_mask[:, None] & t_mask[None, :]
        counts += tl.sum(match.to(tl.int32), axis=1)
    is_hot = e_mask & (counts >= HOT_THRESH)
    is_cold = e_mask & (counts > 0) & (counts < HOT_THRESH)
    pad64 = tl.where(is_hot, tl.cdiv(counts, 64) * 64, 0)
    pad16 = tl.where(is_cold, tl.cdiv(counts, 16) * 16, 0)
    ends64 = tl.cumsum(pad64, axis=0)
    ends16 = tl.cumsum(pad16, axis=0)
    starts64, starts16 = ends64 - pad64, ends16 - pad16
    total64, total16 = tl.sum(pad64, axis=0), tl.sum(pad16, axis=0)
    tl.store(num_post64_ptr, total64)
    tl.store(num_post16_ptr, total16)
    num_post = total64 + total16
    if num_post == 0:
        for t_base in range(0, numel, BLOCK_T):
            t_offs = t_base + tl.arange(0, BLOCK_T)
            tl.store(dst_pos_ptr + t_offs, -1, mask=t_offs < numel)
        return
    for b_base in range(0, total64 // 64, BLOCK_T):
        blocks = b_base + tl.arange(0, BLOCK_T)
        ge = (ends64[:, None] <= blocks[None, :] * 64) & e_mask[:, None]
        tl.store(exp64_ptr + blocks, tl.sum(ge.to(tl.int32), axis=0), mask=blocks < total64 // 64)
    for b_base in range(0, total16 // 16, BLOCK_T):
        blocks = b_base + tl.arange(0, BLOCK_T)
        ge = (ends16[:, None] <= blocks[None, :] * 16) & e_mask[:, None]
        tl.store(exp16_ptr + blocks, tl.sum(ge.to(tl.int32), axis=0), mask=blocks < total16 // 16)
    for s_base in range(0, total64, BLOCK_T):
        pos = s_base + tl.arange(0, BLOCK_T)
        tl.store(sorted64_ptr + pos, numel, mask=pos < total64)
    for s_base in range(0, total16, BLOCK_T):
        pos = s_base + tl.arange(0, BLOCK_T)
        tl.store(sorted16_ptr + pos, numel, mask=pos < total16)

    seen = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for t_base in range(0, numel, BLOCK_T):
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = ((eids[None, :] == e_offs[:, None]) & e_mask[:, None] & t_mask[None, :]).to(tl.int32)
        rk = seen[:, None] + tl.cumsum(match, axis=1) - 1
        pos64 = tl.sum((starts64[:, None] + rk) * match, axis=0)
        pos16 = tl.sum((starts16[:, None] + rk) * match, axis=0)
        hot = tl.sum(match * is_hot[:, None], axis=0) > 0
        cold = tl.sum(match * is_cold[:, None], axis=0) > 0
        tl.store(sorted64_ptr + pos64, t_offs.to(tl.int32), mask=hot)
        tl.store(sorted16_ptr + pos16, t_offs.to(tl.int32), mask=cold)
        dst = tl.where(hot, pos64, tl.where(cold, total64 + pos16, -1))
        tl.store(dst_pos_ptr + t_offs, dst, mask=t_mask)
        seen += tl.sum(match, axis=1)


@triton.jit
def _tma_moe_stage1_swiglu_dual(
    a_ptr, b_desc, c_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_ptr, num_post64_ptr,
    N: tl.constexpr, K: tl.constexpr, num_valid_tokens, TOP_K: tl.constexpr,
    stride_am, stride_ak, stride_cm,
    SWIGLU_LIMIT: tl.constexpr, CLAMP_SWIGLU: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, NUM_CTAS: tl.constexpr, USE_BASE_OFFSET: tl.constexpr,
):
    num_post = tl.load(num_post_ptr)
    if num_post == 0:
        return
    base = tl.load(num_post64_ptr) if USE_BASE_OFFSET else 0
    num_pid_m, num_pid_n = num_post // BLOCK_M, tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    for tile_id in range(tl.program_id(0), num_pid_m * num_pid_n, NUM_CTAS):
        first_pid_m = (tile_id // num_pid_in_group) * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (tile_id % num_pid_in_group) % group_size_m
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        slots = tl.load(sorted_ids_ptr + pos).to(tl.int64)
        valid = slots < num_valid_tokens
        expert = tl.load(expert_ids_ptr + pid_m)
        offs_k = tl.arange(0, BLOCK_K)
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(K // BLOCK_K):
            a = tl.load(a_ptr + (slots[:, None] // TOP_K) * stride_am
                        + (ki * BLOCK_K + offs_k[None, :]) * stride_ak, mask=valid[:, None], other=0.0)
            bg = b_desc.load([expert * (2 * N) + pid_n * BLOCK_N, ki * BLOCK_K])
            acc_g = tl.dot(a, tl.trans(bg), acc_g)
            bu = b_desc.load([expert * (2 * N) + N + pid_n * BLOCK_N, ki * BLOCK_K])
            acc_u = tl.dot(a, tl.trans(bu), acc_u)
        g = acc_g.to(c_ptr.dtype.element_ty).to(tl.float32)
        u = acc_u.to(c_ptr.dtype.element_ty).to(tl.float32)
        if CLAMP_SWIGLU:
            g = tl.minimum(g, SWIGLU_LIMIT)
            u = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        y = (g / (1.0 + tl.exp(-g)) * u).to(c_ptr.dtype.element_ty)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tl.store(c_ptr + (base + pos[:, None]) * stride_cm + cols[None, :], y, mask=valid[:, None])


@triton.jit
def _hot64_moe_stage1_tma(
    a_ptr, b_desc, c_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_ptr,
    N: tl.constexpr, K: tl.constexpr, num_valid_tokens, TOP_K: tl.constexpr,
    stride_am, stride_ak, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, NUM_CTAS: tl.constexpr,
):
    num_post = tl.load(num_post_ptr)
    if num_post == 0:
        return
    num_pid_m, num_pid_n = num_post // BLOCK_M, tl.cdiv(2 * N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    for tile_id in range(tl.program_id(0), num_pid_m * num_pid_n, NUM_CTAS):
        first_pid_m = (tile_id // num_pid_in_group) * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (tile_id % num_pid_in_group) % group_size_m
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        slots = tl.load(sorted_ids_ptr + pos).to(tl.int64)
        expert = tl.load(expert_ids_ptr + pid_m)
        offs_k = tl.arange(0, BLOCK_K)
        # One accumulator for a gate OR up tile; SwiGLU runs after BF16 storage.
        tok_rows = slots // TOP_K
        valid = slots < num_valid_tokens
        a_ptrs = a_ptr + tok_rows[:, None] * stride_am + offs_k[None, :] * stride_ak
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(K // BLOCK_K):
            a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
            b = b_desc.load([expert * (2 * N) + pid_n * BLOCK_N, ki * BLOCK_K])
            acc = tl.dot(a, tl.trans(b), acc)
            a_ptrs += BLOCK_K * stride_ak
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tl.store(c_ptr + pos[:, None] * stride_cm + cols[None, :], acc.to(c_ptr.dtype.element_ty))


@triton.jit
def _hot64_swiglu_kernel(
    c1_ptr, c2_ptr, num_post_ptr, N: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr, CLAMP_SWIGLU: tl.constexpr,
    BLOCK_N: tl.constexpr, NUM_CTAS: tl.constexpr,
):
    num_post = tl.load(num_post_ptr)
    if num_post == 0:
        return
    num_pid_n = tl.cdiv(N, BLOCK_N)
    for tile_id in range(tl.program_id(0), num_post * num_pid_n, NUM_CTAS):
        row = tile_id // num_pid_n
        cols = (tile_id % num_pid_n) * BLOCK_N + tl.arange(0, BLOCK_N)
        g = tl.load(c1_ptr + row * (2 * N) + cols, mask=cols < N, other=0.0).to(tl.float32)
        u = tl.load(c1_ptr + row * (2 * N) + N + cols, mask=cols < N, other=0.0).to(tl.float32)
        if CLAMP_SWIGLU:
            g = tl.minimum(g, SWIGLU_LIMIT)
            u = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        y = (g / (1.0 + tl.exp(-g)) * u).to(c2_ptr.dtype.element_ty)
        tl.store(c2_ptr + row * N + cols, y, mask=cols < N)


@triton.jit
def _tma_moe_stage2_dual(
    a_ptr, b_desc, c_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_ptr, num_post64_ptr,
    N: tl.constexpr, K: tl.constexpr, num_valid_tokens, stride_am, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, NUM_CTAS: tl.constexpr, USE_BASE_OFFSET: tl.constexpr,
):
    num_post = tl.load(num_post_ptr)
    if num_post == 0:
        return
    base = tl.load(num_post64_ptr) if USE_BASE_OFFSET else 0
    num_pid_m, num_pid_n = num_post // BLOCK_M, tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    for tile_id in range(tl.program_id(0), num_pid_m * num_pid_n, NUM_CTAS):
        first_pid_m = (tile_id // num_pid_in_group) * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (tile_id % num_pid_in_group) % group_size_m
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        slots = tl.load(sorted_ids_ptr + pos)
        valid = slots < num_valid_tokens
        expert = tl.load(expert_ids_ptr + pid_m)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(K // BLOCK_K):
            a = tl.load(a_ptr + (base + pos[:, None]) * stride_am + ki * BLOCK_K + offs_k[None, :],
                        mask=valid[:, None], other=0.0)
            b = b_desc.load([expert * N + pid_n * BLOCK_N, ki * BLOCK_K])
            acc = tl.dot(a, tl.trans(b), acc)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tl.store(c_ptr + (base + pos[:, None]) * stride_cm + cols[None, :],
                 acc.to(c_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit
def _align_compact_kernel(
    topk_ids_ptr,       # [numel] int32
    sorted_ids_ptr,     # [max_padded] int32 (slot id or numel)
    expert_ids_ptr,     # [max_blocks] int32
    num_post_ptr,       # [1] int32 (total padded rows)
    dst_pos_ptr,        # [numel] int32 (position in compact sorted buffer, or -1)
    numel,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Align active slots in one CTA, writing only the padded active prefix."""
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    t_base = 0
    while t_base < numel:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = (eids[None, :] == e_offs[:, None]) & e_mask[:, None] & t_mask[None, :]
        counts += tl.sum(match.to(tl.int32), axis=1)
        t_base += BLOCK_T

    padded = ((counts + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    padded = tl.where(e_mask, padded, 0)
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    total_padded = tl.sum(padded, axis=0)
    tl.store(num_post_ptr, total_padded)

    # Only active blocks need expert ids.
    num_blocks = total_padded // BLOCK_M
    b_base = 0
    while b_base < num_blocks:
        b_offs = b_base + tl.arange(0, BLOCK_T)
        b_mask = b_offs < num_blocks
        b_starts = b_offs * BLOCK_M
        ge = (ends[:, None] <= b_starts[None, :]) & e_mask[:, None]
        tl.store(expert_ids_ptr + b_offs, tl.sum(ge.to(tl.int32), axis=0), mask=b_mask)
        b_base += BLOCK_T

    # Sentinel-fill only the active padded prefix.
    s_base = 0
    while s_base < total_padded:
        s_offs = s_base + tl.arange(0, BLOCK_T)
        tl.store(sorted_ids_ptr + s_offs, numel, mask=s_offs < total_padded)
        s_base += BLOCK_T

    cur = starts
    t_base = 0
    while t_base < numel:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < numel
        eids = tl.load(topk_ids_ptr + t_offs, mask=t_mask, other=-1).to(tl.int32)
        match = ((eids[None, :] == e_offs[:, None]) & e_mask[:, None] & t_mask[None, :]).to(tl.int32)
        rank_in_chunk = tl.cumsum(match, axis=1) - 1
        dest_1d = tl.sum((cur[:, None] + rank_in_chunk) * match, axis=0)
        valid = (eids >= 0) & (eids < E) & t_mask
        tl.store(sorted_ids_ptr + dest_1d, t_offs.to(tl.int32), mask=valid)
        tl.store(dst_pos_ptr + t_offs, tl.where(valid, dest_1d, -1), mask=t_mask)
        cur += tl.sum(match, axis=1)
        t_base += BLOCK_T


@triton.jit
def _persistent_moe_stage1_swiglu_kernel(
    a_ptr,              # [M, K] bf16
    b_ptr,              # [E, 2*N, K] bf16 (gate=[0:N], up=[N:2N])
    c_ptr,              # [max_padded, N] bf16, compact sorted rows
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    N: tl.constexpr,    # 2048
    K: tl.constexpr,    # 6144
    num_valid_tokens,
    TOP_K: tl.constexpr,
    stride_am, stride_ak,
    stride_be, stride_bn, stride_bk,
    stride_cm,
    SWIGLU_LIMIT: tl.constexpr,
    CLAMP_SWIGLU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Compute gate and up tiles, then write SwiGLU in compact row order.

    Gate and up round to BF16 before the FP32 activation.
    """
    start_pid = tl.program_id(0)
    num_post = tl.load(num_post_ptr)
    num_pid_m = num_post // BLOCK_M
    num_pid_n = tl.cdiv(N, BLOCK_N)
    total_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n

    offs_k = tl.arange(0, BLOCK_K)
    m_range = tl.arange(0, BLOCK_M)

    tile_id = start_pid
    while tile_id < total_tiles:
        # L2 weight-reuse swizzling across consecutive M-blocks of the same expert.
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        offs_pos = pid_m * BLOCK_M + m_range.to(tl.int64)
        offs_slot = tl.load(sorted_ids_ptr + offs_pos).to(tl.int64)
        tok_mask = offs_slot < num_valid_tokens
        exp_id = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        a_ptrs = a_ptr + (offs_slot[:, None] // TOP_K) * stride_am + offs_k[None, :] * stride_ak
        bg_ptrs = b_ptr + exp_id * stride_be + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        bu_ptrs = b_ptr + exp_id * stride_be + (N + offs_n[None, :]) * stride_bn + offs_k[:, None] * stride_bk

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(a_ptrs, mask=tok_mask[:, None], other=0.0)
            bg = tl.load(bg_ptrs)
            acc_g = tl.dot(a, bg, acc_g)
            bu = tl.load(bu_ptrs)
            acc_u = tl.dot(a, bu, acc_u)
            a_ptrs += BLOCK_K * stride_ak
            bg_ptrs += BLOCK_K * stride_bk
            bu_ptrs += BLOCK_K * stride_bk

        # Preserve the separately materialized gate/up BF16 rounding boundary.
        g = acc_g.to(c_ptr.dtype.element_ty).to(tl.float32)
        u = acc_u.to(c_ptr.dtype.element_ty).to(tl.float32)
        if CLAMP_SWIGLU:
            g = tl.minimum(g, SWIGLU_LIMIT)
            u = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        y = (g / (1.0 + tl.exp(-g)) * u).to(c_ptr.dtype.element_ty)

        c_ptrs = c_ptr + offs_pos[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, y, mask=tok_mask[:, None])
        tile_id += NUM_SMS


@triton.jit
def _persistent_moe_stage2_kernel(
    a_ptr,              # [max_padded, K=2048] bf16 (compact sorted rows)
    b_ptr,              # [E, N=6144, K=2048] bf16
    c_ptr,              # [max_padded, N=6144] bf16 (compact sorted rows)
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    N: tl.constexpr,    # 6144
    K: tl.constexpr,    # 2048
    num_valid_tokens,
    stride_am,
    stride_be, stride_bn, stride_bk,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Persistent down projection over the compact active rows."""
    start_pid = tl.program_id(0)
    num_post = tl.load(num_post_ptr)
    num_pid_m = num_post // BLOCK_M
    num_pid_n = tl.cdiv(N, BLOCK_N)
    total_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n

    offs_k = tl.arange(0, BLOCK_K)
    m_range = tl.arange(0, BLOCK_M)

    tile_id = start_pid
    while tile_id < total_tiles:
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        offs_pos = pid_m * BLOCK_M + m_range.to(tl.int64)
        offs_slot = tl.load(sorted_ids_ptr + offs_pos).to(tl.int64)
        tok_mask = offs_slot < num_valid_tokens
        exp_id = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        a_ptrs = a_ptr + offs_pos[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + exp_id * stride_be + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(a_ptrs, mask=tok_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + offs_pos[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=tok_mask[:, None] & (offs_n[None, :] < N))
        tile_id += NUM_SMS


@triton.jit
def _compact_weighted_sum_kernel(
    c3_ptr,        # [max_padded, H] bf16
    dst_pos_ptr,   # [M, TOP_K] int32 (-1 if non-local)
    topk_w_ptr,    # [M, TOP_K] fp32
    out_ptr,       # [M, H] bf16
    M,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    shared_ptr,
    shared_stride,
    SHARED_OFFSET: tl.constexpr,
    SHARED_ROWS: tl.constexpr,
    SHARED_GROUP_ROWS: tl.constexpr,
    SHARED_GROUP_STRIDE: tl.constexpr,
    ROW_ORIGIN: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    COMPACT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        if COMPACT:
            pos = tl.load(dst_pos_ptr + tok * TOP_K + k)
        else:
            pos = tok * TOP_K + k
        w = tl.load(topk_w_ptr + tok * TOP_K + k).to(tl.float32)
        if (pos >= 0) & (w != 0.0):
            v = tl.load(c3_ptr + pos.to(tl.int64) * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            acc += v * w
    result = acc.to(out_ptr.dtype.element_ty)
    if HAS_SHARED:
        relative = tok + ROW_ORIGIN - SHARED_OFFSET
        group = relative // SHARED_GROUP_STRIDE
        within = relative % SHARED_GROUP_STRIDE
        shared_row = group * SHARED_GROUP_ROWS + within
        selected = (relative >= 0) & (within < SHARED_GROUP_ROWS) & (shared_row < SHARED_ROWS)
        if selected:
            shared = tl.load(shared_ptr + shared_row * shared_stride + h_offs,
                             mask=h_mask, other=0.0).to(tl.float32)
            # Match a separately stored routed sum followed by BF16 add_.
            result = (result.to(tl.float32) + shared).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok * H + h_offs, result, mask=h_mask)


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
        block_t, align_warps = _align_launch(block_e, numel, (256, 4))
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
            num_warps=align_warps,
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
    if m_slots <= 1024 or (num_experts <= 16 and m_slots <= 4096):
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


def _validate_shared_add(shared, x, h, out, offset, group_rows, group_stride):
    if shared is None:
        if offset != 0 or group_rows is not None or group_stride is not None:
            raise ValueError("shared_add row parameters require shared_add")
        return None
    if shared.ndim != 2 or shared.shape[1] != h:
        raise ValueError("shared_add must have shape (R, H)")
    if shared.dtype != x.dtype or shared.device != x.device:
        raise ValueError("shared_add must match x dtype and device")
    if shared.stride(1) != 1 or shared.stride(0) < h:
        raise ValueError("shared_add must have contiguous columns and nonoverlapping rows")
    rows = shared.shape[0]
    group_rows = max(rows, 1) if group_rows is None else group_rows
    group_stride = group_rows if group_stride is None else group_stride
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (offset, group_rows, group_stride)):
        raise ValueError("shared_add row parameters must be integers")
    if offset < 0 or group_rows <= 0 or group_stride < group_rows or rows % group_rows:
        raise ValueError("Invalid shared_add row grouping")
    end = offset + ((rows // group_rows - 1) * group_stride + group_rows if rows else 0)
    if end > x.shape[0]:
        raise ValueError("shared_add destination rows exceed output")
    if out is not None and out.untyped_storage().data_ptr() == shared.untyped_storage().data_ptr():
        raise ValueError("shared_add must not alias out")
    return dict(shared_ptr=shared, shared_stride=shared.stride(0),
                SHARED_OFFSET=offset, SHARED_ROWS=rows, SHARED_GROUP_ROWS=group_rows,
                SHARED_GROUP_STRIDE=group_stride, ROW_ORIGIN=0, HAS_SHARED=rows > 0)


def _shared_launch_args(shared_args, out):
    if shared_args is not None:
        return shared_args
    return dict(shared_ptr=out, shared_stride=out.stride(0), SHARED_OFFSET=0,
                SHARED_ROWS=0, SHARED_GROUP_ROWS=1, SHARED_GROUP_STRIDE=1,
                ROW_ORIGIN=0, HAS_SHARED=False)


def _validate_moe_out(out: torch.Tensor, x: torch.Tensor, h: int) -> None:
    if out.shape != (x.shape[0], h):
        raise ValueError(f"out.shape must be {(x.shape[0], h)}, got {tuple(out.shape)}")
    if out.dtype != x.dtype:
        raise ValueError(f"out.dtype must be {x.dtype}, got {out.dtype}")
    if out.device != x.device:
        raise ValueError(f"out.device must be {x.device}, got {out.device}")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")


def _fused_moe_bf16_persistent(
    x, w13, w2, topk_weights, topk_ids, *, swiglu_limit,
    out: torch.Tensor | None = None,
    shared_args: dict | None = None,
):
    """Compact resident-expert execution with a device-side active tile count."""
    m, k = x.shape
    e, n2, _ = w13.shape
    n, h = n2 // 2, w2.shape[1]
    if out is not None:
        _validate_moe_out(out, x, h)
    else:
        out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    # Below 257 tokens (B<=256), hot experts are rare and single-stream BM=16
    # avoids the dual-stream fork/join cost; above 256 (B>=384), hot-expert
    # skew dominates and concurrent dual-tile TMA wins end-to-end.
    if (m >= _DUAL_TILE_MIN_TOKENS and n % 128 == 0 and k % 64 == 0 and h % 128 == 0
            and w13.is_contiguous() and w2.is_contiguous()
            and _has_hopper_tma(x.device) and _get_tensor_descriptor_cls() is not None):
        return _fused_moe_bf16_dual_tile_tma(
            x, w13, w2, topk_weights, topk_ids, swiglu_limit=swiglu_limit, out=out,
            shared_args=shared_args,
        )
    top_k = topk_ids.shape[1]
    numel = m * top_k
    block_m = 16
    max_padded = numel + e * (block_m - 1)
    max_blocks = triton.cdiv(max_padded, block_m)
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=x.device)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=x.device)
    num_post = torch.empty((1,), dtype=torch.int32, device=x.device)
    dst_pos = torch.empty((numel,), dtype=torch.int32, device=x.device)
    c2 = torch.empty((max_padded, n), dtype=x.dtype, device=x.device)
    c3 = torch.empty((max_padded, h), dtype=x.dtype, device=x.device)
    block_e = max(2, triton.next_power_of_2(e))
    block_t, align_warps = _align_launch(block_e, numel, (512, 8) if numel > 256 else (256, 4))
    # One CTA counts and compacts all slots; BLOCK_T is its loop stride.
    _align_compact_kernel[(1,)](
        topk_ids.reshape(-1).contiguous(), sorted_ids, expert_ids, num_post, dst_pos,
        numel, E=e, BLOCK_M=block_m, BLOCK_E=block_e,
        BLOCK_T=block_t, num_warps=align_warps,
    )
    num_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    stage1_ctas = min(2 * num_sms, max_blocks * triton.cdiv(n, 64))
    stage2_ctas = min(2 * num_sms, max_blocks * triton.cdiv(h, 128))
    _persistent_moe_stage1_swiglu_kernel[(stage1_ctas,)](
        x, w13, c2, sorted_ids, expert_ids, num_post,
        N=n, K=k, num_valid_tokens=numel, TOP_K=top_k,
        stride_am=x.stride(0), stride_ak=x.stride(1),
        stride_be=w13.stride(0), stride_bn=w13.stride(1), stride_bk=w13.stride(2),
        stride_cm=c2.stride(0),
        SWIGLU_LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        CLAMP_SWIGLU=swiglu_limit is not None,
        BLOCK_M=block_m, BLOCK_N=64, BLOCK_K=64, GROUP_M=32, NUM_SMS=stage1_ctas,
        num_warps=4, num_stages=4,
    )
    _persistent_moe_stage2_kernel[(stage2_ctas,)](
        c2, w2, c3, sorted_ids, expert_ids, num_post,
        N=h, K=n, num_valid_tokens=numel, stride_am=c2.stride(0),
        stride_be=w2.stride(0), stride_bn=w2.stride(1), stride_bk=w2.stride(2),
        stride_cm=c3.stride(0), BLOCK_M=block_m, BLOCK_N=128, BLOCK_K=64,
        GROUP_M=32, NUM_SMS=stage2_ctas, num_warps=4, num_stages=4,
    )
    _compact_weighted_sum_kernel[(m, triton.cdiv(h, 512))](
        c3, dst_pos, topk_weights.float().contiguous(), out,
        m, H=h, TOP_K=top_k, BLOCK_H=512, num_warps=4,
        COMPACT=True, **_shared_launch_args(shared_args, out),
    )
    return out


def _fused_moe_bf16_dual_tile_tma(
    x, w13, w2, topk_weights, topk_ids, *, swiglu_limit,
    out: torch.Tensor | None = None,
    shared_args: dict | None = None,
):
    """Run single-owner hot/cold experts concurrently, joining before reduction."""
    m, k = x.shape
    e, n2, _ = w13.shape
    n, h = n2 // 2, w2.shape[1]
    if out is None:
        out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    else:
        _validate_moe_out(out, x, h)
    top_k = topk_ids.shape[1]
    numel = m * top_k
    max_pad64 = numel + e * 64
    max_pad16 = e * (((_DUAL_TILE_HOT_THRESH - 1 + 15) // 16) * 16)
    max_blk64, max_blk16 = max_pad64 // 64, max_pad16 // 16
    s64 = torch.empty((max_pad64,), dtype=torch.int32, device=x.device)
    s16 = torch.empty((max_pad16,), dtype=torch.int32, device=x.device)
    e64 = torch.empty((max_blk64,), dtype=torch.int32, device=x.device)
    e16 = torch.empty((max_blk16,), dtype=torch.int32, device=x.device)
    n64 = torch.empty((1,), dtype=torch.int32, device=x.device)
    n16 = torch.empty((1,), dtype=torch.int32, device=x.device)
    dst_pos = torch.empty((numel,), dtype=torch.int32, device=x.device)
    c1 = torch.empty((max_pad64, 2 * n), dtype=x.dtype, device=x.device)
    # Cold rows start at the device-computed total64, not at max_pad64.
    c2 = torch.empty((max_pad64 + max_pad16, n), dtype=x.dtype, device=x.device)
    c3 = torch.empty((max_pad64 + max_pad16, h), dtype=x.dtype, device=x.device)
    descriptor_cls = _get_tensor_descriptor_cls()
    if descriptor_cls is None:
        raise RuntimeError("Dual-tile MoE requires Triton TensorDescriptor")
    d13_64 = descriptor_cls.from_tensor(w13.view(e * 2 * n, k), [64, 64])
    d2_64 = descriptor_cls.from_tensor(w2.view(e * h, n), [64, 64])
    d13_16 = descriptor_cls.from_tensor(w13.view(e * 2 * n, k), [64, 64])
    d2_16 = descriptor_cls.from_tensor(w2.view(e * h, n), [128, 64])
    num_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    aux_stream, ev_align, ev_cold = _get_moe_aux_resources(x.device)
    ms = torch.cuda.current_stream(x.device)
    block_e = max(2, triton.next_power_of_2(e))
    block_t, align_warps = _align_launch(
        block_e, numel, (1024, 8) if numel >= 1024 else ((512, 8) if numel > 256 else (256, 4)),
    )
    _align_dual_tile_kernel[(1,)](
        topk_ids.reshape(-1).contiguous(), s64, s16, e64, e16, n64, n16, dst_pos, numel,
        E=e, HOT_THRESH=_DUAL_TILE_HOT_THRESH, BLOCK_E=block_e,
        BLOCK_T=block_t, num_warps=align_warps,
    )
    ev_align.record(ms)
    limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(ev_align)
        cold1_ctas = min(2 * num_sms, max_blk16 * triton.cdiv(n, 64))
        _tma_moe_stage1_swiglu_dual[(cold1_ctas,)](
            x, d13_16, c2, s16, e16, n16, n64,
            N=n, K=k, num_valid_tokens=numel, TOP_K=top_k,
            stride_am=x.stride(0), stride_ak=x.stride(1), stride_cm=c2.stride(0),
            SWIGLU_LIMIT=limit, CLAMP_SWIGLU=swiglu_limit is not None,
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, NUM_CTAS=cold1_ctas,
            USE_BASE_OFFSET=True, num_warps=4, num_stages=5,
        )
        cold2_ctas = min(2 * num_sms, max_blk16 * triton.cdiv(h, 128))
        _tma_moe_stage2_dual[(cold2_ctas,)](
            c2, d2_16, c3, s16, e16, n16, n64,
            N=h, K=n, num_valid_tokens=numel, stride_am=c2.stride(0), stride_cm=c3.stride(0),
            BLOCK_M=16, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, NUM_CTAS=cold2_ctas,
            USE_BASE_OFFSET=True, num_warps=4, num_stages=4,
        )
        ev_cold.record(aux_stream)
    hot1_ctas = min(2 * num_sms, max_blk64 * triton.cdiv(2 * n, 64))
    _hot64_moe_stage1_tma[(hot1_ctas,)](
        x, d13_64, c1, s64, e64, n64,
        N=n, K=k, num_valid_tokens=numel, TOP_K=top_k,
        stride_am=x.stride(0), stride_ak=x.stride(1), stride_cm=c1.stride(0),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, NUM_CTAS=hot1_ctas,
        num_warps=4, num_stages=4,
    )
    act_ctas = min(2 * num_sms, max_pad64 * triton.cdiv(n, 1024))
    _hot64_swiglu_kernel[(act_ctas,)](
        c1, c2, n64, N=n, SWIGLU_LIMIT=limit, CLAMP_SWIGLU=swiglu_limit is not None,
        BLOCK_N=1024, NUM_CTAS=act_ctas, num_warps=4,
    )
    hot2_ctas = min(2 * num_sms, max_blk64 * triton.cdiv(h, 64))
    _tma_moe_stage2_dual[(hot2_ctas,)](
        c2, d2_64, c3, s64, e64, n64, n64,
        N=h, K=n, num_valid_tokens=numel, stride_am=c2.stride(0), stride_cm=c3.stride(0),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, NUM_CTAS=hot2_ctas,
        USE_BASE_OFFSET=False, num_warps=4, num_stages=4,
    )
    # ms.wait_event(ev_cold) already joins aux_stream back onto ms before any
    # local scratch tensor is freed; calling record_stream(aux_stream) here
    # prevents CUDA-graph pool recycling across layers (+6 GiB across 77 layers).
    ms.wait_event(ev_cold)
    _compact_weighted_sum_kernel[(m, triton.cdiv(h, 512))](
        c3, dst_pos, topk_weights.float().contiguous(), out,
        m, H=h, TOP_K=top_k, BLOCK_H=512, num_warps=4,
        COMPACT=True, **_shared_launch_args(shared_args, out),
    )
    return out


def _fused_moe_bf16_chunk(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float | None,
    shared_args: dict | None = None,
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

    if shared_args is None:
        out = moe_weighted_sum_triton(
            c3.view(M, top_k, H), topk_weights.to(torch.float32)
        )
    else:
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _compact_weighted_sum_kernel[(M, triton.cdiv(H, 512))](
            c3, topk_ids, topk_weights.float().contiguous(), out,
            M, H=H, TOP_K=top_k, BLOCK_H=512, num_warps=4,
            COMPACT=False, **_shared_launch_args(shared_args, out),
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
    out: torch.Tensor | None = None,
    shared_add: torch.Tensor | None = None,
    shared_add_row_offset: int = 0,
    shared_add_rows_per_group: int | None = None,
    shared_add_group_stride: int | None = None,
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
        out: optional contiguous (M, H) output on x's device and in x.dtype.
        shared_add: optional (R, H) addition, after rounding the routed sum
            to x.dtype. Must not alias out. Contiguous columns are required.
        shared_add_row_offset: first destination row for shared_add.
        shared_add_rows_per_group: consecutive rows per shared group (default R).
        shared_add_group_stride: destination distance between groups (default
            rows_per_group). Shared row s is added at offset +
            (s // rows_per_group) * group_stride + s % rows_per_group.

    Input x may have padded rows: stride(1) == 1 and stride(0) >= K.
    No activation copy is made for this layout.

    Returns:
        (M, H) tensor in x.dtype: sum_k topk_weights[m, k] * expert(x[m]).
    """
    assert x.dim() == 2 and w13.dim() == 3 and w2.dim() == 3
    M, K = x.shape
    if x.stride(1) != 1 or x.stride(0) < K:
        raise ValueError("x must have contiguous columns and nonoverlapping rows")
    E, N2, _ = w13.shape
    N = N2 // 2
    H = w2.shape[1]
    if out is not None:
        _validate_moe_out(out, x, H)
    assert w13.shape[2] == K and w2.shape[2] == N and w2.shape[0] == E
    if E <= 0 or N2 % 2 or topk_ids.ndim != 2 or topk_ids.shape[0] != M:
        raise ValueError("Invalid expert or routing shapes")
    if topk_weights.shape != topk_ids.shape or topk_ids.shape[1] == 0:
        raise ValueError("Routing weights and ids must share a nonempty top-k dimension")
    if swiglu_limit is not None and swiglu_limit <= 0:
        raise ValueError(f"swiglu_limit must be positive, got {swiglu_limit!r}")
    shared_args = _validate_shared_add(
        shared_add, x, H, out, shared_add_row_offset,
        shared_add_rows_per_group, shared_add_group_stride,
    )
    if M == 0:
        return out if out is not None else torch.empty((0, H), dtype=x.dtype, device=x.device)
    if (x.is_cuda and x.dtype == torch.bfloat16
            and w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
            and E <= _ALIGN_TRITON_MAX_EXPERTS
            and topk_ids.numel() <= _ALIGN_TRITON_MAX_SLOTS
            and N % 64 == 0 and K % 64 == 0):
        return _fused_moe_bf16_persistent(
            x, w13, w2, topk_weights, topk_ids, swiglu_limit=swiglu_limit,
            out=out, shared_args=shared_args,
        )
    _warn_nonpersistent("requires CUDA BF16, E <= 64, slots <= 8192 and N/K divisible by 64")
    if M <= _MAX_CHUNK_TOKENS:
        result = _fused_moe_bf16_chunk(
            x, w13, w2, topk_weights, topk_ids, swiglu_limit=swiglu_limit,
            **({"shared_args": shared_args} if shared_args is not None else {}),
        )
        return result if out is None else out.copy_(result)
    if out is None:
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
                **({"shared_args": {**shared_args, "ROW_ORIGIN": start}}
                   if shared_args is not None else {}),
            )
        )
    return out
