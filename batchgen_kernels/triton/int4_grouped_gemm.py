"""INT4 offset decoding and grouped GEMM for 3D expert layouts."""

import triton
import triton.language as tl


# =============================================================================
# Triton JIT Helpers
# =============================================================================

@triton.jit
def _int4_offset_decode(nibble):
    """Decode unsigned 4-bit nibble [0,15] to signed [-8,+7].

    Offset encoding (compressed-tensors standard): signed = nibble - 8.
    """
    return nibble - 8


# =============================================================================
# 3D Grouped INT4 W4A16 GEMM Kernel
# =============================================================================

@triton.jit
def fused_int4_grouped_gemm_kernel_3d(
    # Input [E, M_max, K] BF16
    lhs_ptr,
    # Weight pointer arrays [num_experts] int64
    rhs_ptrs_ptr,           # -> [N, K//2] uint8 packed INT4
    rhs_scale_ptrs_ptr,     # -> [N, K//32] bf16
    # Per-expert token counts [num_experts] int32
    expert_tokens_ptr,
    # Output [E, M_max, N] BF16
    output_ptr,
    # Dimensions
    M_max, N, K,
    # Strides for lhs [E, M_max, K]
    stride_lhs_e, stride_lhs_m, stride_lhs_k,
    # Strides for rhs weights [N, K//2] uint8
    stride_rhs_n, stride_rhs_k_packed,
    # Strides for scales [N, K//32] bf16
    stride_scale_n, stride_scale_k,
    # Strides for output [E, M_max, N]
    stride_out_e, stride_out_m, stride_out_n,
    # Stride for pointer arrays
    stride_ptrs,
    # Block sizes
    BLOCK_M: tl.constexpr,  # 64
    BLOCK_N: tl.constexpr,  # 64
    BLOCK_K: tl.constexpr,  # Ignored — kernel uses 32-wide K blocks internally
):
    """Grouped INT4 W4A16 GEMM following DeepSeek-V3 3D layout pattern.

    Grid: (num_experts, cdiv(N, BLOCK_N))
    - axis 0: expert index
    - axis 1: N-block index

    Each thread block handles one (expert, N-block) pair and loops over:
    - M-blocks (tokens for that expert)
    - K-blocks (32-wide, matching INT4 scale granularity)

    INT4 dequant is simpler than MXFP4:
    - Offset-decode nibble (1 subtract) vs FP4 decode (2 tl.where + IEEE754 bitcast)
    - bf16 multiply vs ldexp (exponent bit manipulation)
    - bf16 scale direct load vs uint8→int32 exponent conversion
    """
    expert_idx = tl.program_id(axis=0)
    n_pid = tl.program_id(axis=1)

    # Early exit for empty experts
    gm = tl.load(expert_tokens_ptr + expert_idx).to(tl.int32)
    if gm == 0:
        return

    # Base pointers for this expert's input/output slices
    cur_lhs_ptr = lhs_ptr + expert_idx * stride_lhs_e
    cur_out_ptr = output_ptr + expert_idx * stride_out_e

    # Load weight and scale pointers for this expert
    rhs_base_ptr = tl.load(rhs_ptrs_ptr + expert_idx * stride_ptrs).to(tl.pointer_type(tl.uint8))
    scale_base_ptr = tl.load(rhs_scale_ptrs_ptr + expert_idx * stride_ptrs).to(tl.pointer_type(tl.bfloat16))

    # N-block offset
    offs_n = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Process all M-blocks for this expert
    num_m_blocks = tl.cdiv(gm, BLOCK_M)

    for m_block in range(num_m_blocks):
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < gm

        # FP32 accumulator for precision
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # K-loop: 32 K values per iteration (one INT4 scale group)
        num_k_blocks = K // 32

        for k_block in range(num_k_blocks):
            k_start = k_block * 32

            # ===== Load packed INT4 weights [BLOCK_N, 16] for 32 K values =====
            k_packed = k_start // 2  # Packed byte index
            offs_k_packed = tl.arange(0, 16)  # 32 values / 2 per byte = 16 bytes
            rhs_ptrs = rhs_base_ptr + offs_n[:, None] * stride_rhs_n + \
                       (k_packed + offs_k_packed[None, :]) * stride_rhs_k_packed
            rhs_packed = tl.load(rhs_ptrs, mask=n_mask[:, None], other=0)

            # ===== Extract nibbles and offset-decode =====
            lo = _int4_offset_decode((rhs_packed & 0x0F).to(tl.int32))   # [BLOCK_N, 16]
            hi = _int4_offset_decode(((rhs_packed >> 4) & 0x0F).to(tl.int32))  # [BLOCK_N, 16]

            # ===== Load bf16 scale (one per 32 K values, per N row) =====
            # Direct bf16 load — no uint8→exponent conversion needed
            scale_ptrs = scale_base_ptr + offs_n * stride_scale_n + k_block * stride_scale_k
            scale_val = tl.load(scale_ptrs, mask=n_mask, other=0.0).to(tl.bfloat16)

            # ===== Apply scale: int_val * bf16_scale → bf16 =====
            scale_broadcast = scale_val[:, None] + tl.zeros((1, 16), dtype=tl.bfloat16)
            lo_scaled = lo.to(tl.bfloat16) * scale_broadcast  # [BLOCK_N, 16]
            hi_scaled = hi.to(tl.bfloat16) * scale_broadcast  # [BLOCK_N, 16]

            # ===== Interleave lo/hi → [BLOCK_N, 32] =====
            # tl.join: [N,16] + [N,16] → [N,16,2]
            # tl.reshape: [N,16,2] → [N,32] with order [lo0,hi0,lo1,hi1,...] = [K0,K1,...]
            val_joined = tl.join(lo_scaled, hi_scaled)
            val_interleaved = tl.reshape(val_joined, (BLOCK_N, 32))

            # ===== Load LHS tile [BLOCK_M, 32] =====
            offs_k = tl.arange(0, 32)
            lhs_ptrs = cur_lhs_ptr + offs_m[:, None] * stride_lhs_m + \
                       (k_start + offs_k[None, :]) * stride_lhs_k
            lhs_tile = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)

            # ===== BF16 GEMM: [BLOCK_M, 32] @ [32, BLOCK_N] → accumulate =====
            acc += tl.dot(
                lhs_tile.to(tl.bfloat16),
                tl.trans(val_interleaved),
                allow_tf32=False,
            ).to(tl.float32)

        # Store output [BLOCK_M, BLOCK_N]
        out_ptrs = cur_out_ptr + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
        out_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
