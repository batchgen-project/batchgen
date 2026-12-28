# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                                #
#  licensed under the apache license, version 2.0 (the "license");               #
# ---------------------------------------------------------------------------- #

"""Fused Triton pack/unpack kernels for Kimi-K3 mixed_comm MoE EP dispatch.

Replaces the 4 separate pre-allgather copies (latent_slice FP32->BF16 cast +
3 strided packed_in slice copies) and 3 separate post-allgather copies
(all_indices, all_weights, and the 4D sharded-latent permute copy) with two
single-launch Triton kernels: ``pack_moe_dispatch`` and ``unpack_moe_dispatch``.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - environment dependent
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:  # noqa: BLE001
    _TRITON_OK = False


def moe_dispatch_pack_triton_available() -> bool:
    return _TRITON_OK


if _TRITON_OK:

    @triton.jit
    def _pack_moe_dispatch_kernel(
        latent_ptr,          # BF16 [lt, latent_size] or FP32 [tp*lt, latent_cols] (strided)
        idx_ptr,             # int32 [lt, top_k]
        weight_ptr,          # fp32 [lt, top_k]
        packed_bf16_ptr,     # packed_in.view(bf16) [lt, 2 * packed_cols]
        packed_i32_ptr,      # packed_in.view(int32) [lt, packed_cols]
        packed_f32_ptr,      # packed_in [lt, packed_cols]
        latent_row_stride,   # stride(0) of latent_ptr
        TP_SIZE: tl.constexpr,
        LATENT_COLS: tl.constexpr,
        LATENT_SIZE: tl.constexpr,
        LATENT_F32_COLS: tl.constexpr,
        TOP_K: tl.constexpr,
        PACKED_COLS: tl.constexpr,
        FROM_FUSED_SHARDED: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, LATENT_SIZE)
        if FROM_FUSED_SHARDED:
            sub_r = offs // LATENT_COLS
            sub_c = offs - sub_r * LATENT_COLS
            src_row = row * TP_SIZE + sub_r
            val = tl.load(latent_ptr + src_row * latent_row_stride + sub_c).to(tl.bfloat16)
        else:
            val = tl.load(latent_ptr + row * latent_row_stride + offs).to(tl.bfloat16)
        tl.store(packed_bf16_ptr + row * (2 * PACKED_COLS) + offs, val)

        k_offs = tl.arange(0, TOP_K)
        idx_val = tl.load(idx_ptr + row * TOP_K + k_offs)
        w_val = tl.load(weight_ptr + row * TOP_K + k_offs)
        tl.store(packed_i32_ptr + row * PACKED_COLS + LATENT_F32_COLS + k_offs, idx_val)
        tl.store(packed_f32_ptr + row * PACKED_COLS + LATENT_F32_COLS + TOP_K + k_offs, w_val)

    @triton.jit(do_not_specialize=("local_tokens",))
    def _unpack_moe_dispatch_kernel(
        packed_bf16_ptr,     # packed_out.view(bf16) [world*lt, 2 * packed_cols]
        packed_i32_ptr,      # packed_out.view(int32) [world*lt, packed_cols]
        packed_f32_ptr,      # packed_out [world*lt, packed_cols]
        all_latent_ptr,      # bf16 [world*lt, latent_size]
        all_idx_ptr,         # int32 [world*lt, top_k]
        all_weight_ptr,      # fp32 [world*lt, top_k]
        local_tokens,
        WORLD_SIZE: tl.constexpr,
        TP_SIZE: tl.constexpr,
        LATENT_COLS: tl.constexpr,
        LATENT_SIZE: tl.constexpr,
        LATENT_F32_COLS: tl.constexpr,
        TOP_K: tl.constexpr,
        PACKED_COLS: tl.constexpr,
        LATENT_SHARDED: tl.constexpr,
    ):
        gid = tl.program_id(0).to(tl.int64)
        k_offs = tl.arange(0, TOP_K)
        idx_val = tl.load(packed_i32_ptr + gid * PACKED_COLS + LATENT_F32_COLS + k_offs)
        w_val = tl.load(packed_f32_ptr + gid * PACKED_COLS + LATENT_F32_COLS + TOP_K + k_offs)
        tl.store(all_idx_ptr + gid * TOP_K + k_offs, idx_val)
        tl.store(all_weight_ptr + gid * TOP_K + k_offs, w_val)

        if LATENT_SHARDED:
            # Destination row gid = l * TP_SIZE + t holds all world ranks' slices
            # for (l, t): src[w, l, t, c] -> all_latent[l, t, w, c].
            l_idx = gid // TP_SIZE
            t_idx = gid - l_idx * TP_SIZE
            c_offs = tl.arange(0, LATENT_COLS)
            for w in tl.static_range(0, WORLD_SIZE):
                src_row = w * local_tokens + l_idx
                v = tl.load(
                    packed_bf16_ptr
                    + src_row * (2 * PACKED_COLS)
                    + t_idx * LATENT_COLS
                    + c_offs
                )
                tl.store(
                    all_latent_ptr + gid * LATENT_SIZE + w * LATENT_COLS + c_offs,
                    v,
                )
        else:
            offs = tl.arange(0, LATENT_SIZE)
            v = tl.load(packed_bf16_ptr + gid * (2 * PACKED_COLS) + offs)
            tl.store(all_latent_ptr + gid * LATENT_SIZE + offs, v)


def supports_moe_dispatch_pack(
    latent_size: int, top_k: int, tp_size: int, world_size: int
) -> bool:
    if not _TRITON_OK:
        return False
    if latent_size <= 0 or (latent_size & (latent_size - 1)) != 0:
        return False
    if top_k <= 0 or (top_k & (top_k - 1)) != 0:
        return False
    if latent_size % tp_size != 0:
        return False
    latent_cols = latent_size // tp_size
    return (latent_cols & (latent_cols - 1)) == 0 and world_size == tp_size


def pack_moe_dispatch_triton(
    latent_src: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    packed_in: torch.Tensor,
    *,
    latent_size: int,
    top_k: int,
    tp_size: int,
    from_fused_sharded: bool = False,
) -> None:
    """Pack (latent, topk_idx, topk_weight) into packed_in in one Triton kernel."""
    local_tokens = int(packed_in.shape[0])
    if local_tokens == 0:
        return
    packed_cols = int(packed_in.shape[1])
    latent_f32_cols = latent_size // 2
    latent_cols = latent_size // tp_size
    if from_fused_sharded:
        row_stride = int(latent_src.stride(0))
    else:
        latent_src = latent_src.reshape(local_tokens, latent_size)
        row_stride = int(latent_src.stride(0))
    _pack_moe_dispatch_kernel[(local_tokens,)](
        latent_src,
        topk_idx,
        topk_weight,
        packed_in.view(torch.bfloat16),
        packed_in.view(torch.int32),
        packed_in,
        row_stride,
        TP_SIZE=int(tp_size),
        LATENT_COLS=int(latent_cols),
        LATENT_SIZE=int(latent_size),
        LATENT_F32_COLS=int(latent_f32_cols),
        TOP_K=int(top_k),
        PACKED_COLS=int(packed_cols),
        FROM_FUSED_SHARDED=bool(from_fused_sharded),
        num_warps=4,
    )


def unpack_moe_dispatch_triton(
    packed_out: torch.Tensor,
    all_latent: torch.Tensor,
    all_indices: torch.Tensor,
    all_weights: torch.Tensor,
    *,
    local_tokens: int,
    world_size: int,
    tp_size: int,
    latent_size: int,
    top_k: int,
    latent_sharded: bool,
) -> None:
    """Unpack packed_out into (all_latent, all_indices, all_weights) in one kernel."""
    global_tokens = int(packed_out.shape[0])
    if global_tokens == 0:
        return
    packed_cols = int(packed_out.shape[1])
    latent_f32_cols = latent_size // 2
    latent_cols = latent_size // tp_size
    _unpack_moe_dispatch_kernel[(global_tokens,)](
        packed_out.view(torch.bfloat16),
        packed_out.view(torch.int32),
        packed_out,
        all_latent,
        all_indices,
        all_weights,
        int(local_tokens),
        WORLD_SIZE=int(world_size),
        TP_SIZE=int(tp_size),
        LATENT_COLS=int(latent_cols),
        LATENT_SIZE=int(latent_size),
        LATENT_F32_COLS=int(latent_f32_cols),
        TOP_K=int(top_k),
        PACKED_COLS=int(packed_cols),
        LATENT_SHARDED=bool(latent_sharded),
        num_warps=4,
    )
