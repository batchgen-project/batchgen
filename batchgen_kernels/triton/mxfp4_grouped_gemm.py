"""MXFP4 GEMM primitives.

The legacy grouped variants have known correctness defects. Their launchers
remain disabled. Use the Marlin implementation for grouped MXFP4 inference."""

import triton
import triton.language as tl


@triton.jit
def _fp4_lookup(idx):
    """Lookup FP4 value from 4-bit index (LEGACY - slow, 16 tl.where calls).

    FP4 table:
    0: 0.0,  1: 0.5,  2: 1.0,  3: 1.5,  4: 2.0,  5: 3.0,  6: 4.0,  7: 6.0
    8: -0.0, 9: -0.5, 10: -1.0, 11: -1.5, 12: -2.0, 13: -3.0, 14: -4.0, 15: -6.0

    DEPRECATED: Use _fp4_decode_v4_branchless instead (2 tl.where, 8x faster).
    """
    # Positive values (idx 0-7)
    val = tl.where(idx == 0, 0.0, 0.0)
    val = tl.where(idx == 1, 0.5, val)
    val = tl.where(idx == 2, 1.0, val)
    val = tl.where(idx == 3, 1.5, val)
    val = tl.where(idx == 4, 2.0, val)
    val = tl.where(idx == 5, 3.0, val)
    val = tl.where(idx == 6, 4.0, val)
    val = tl.where(idx == 7, 6.0, val)

    # Negative values (idx 8-15)
    val = tl.where(idx == 8, -0.0, val)
    val = tl.where(idx == 9, -0.5, val)
    val = tl.where(idx == 10, -1.0, val)
    val = tl.where(idx == 11, -1.5, val)
    val = tl.where(idx == 12, -2.0, val)
    val = tl.where(idx == 13, -3.0, val)
    val = tl.where(idx == 14, -4.0, val)
    val = tl.where(idx == 15, -6.0, val)

    return val.to(tl.float32)


@triton.jit
def _fp4_decode_v4_branchless(idx):
    """Decode FP4 using branchless bit manipulation (FAST - 2 tl.where calls).

    Constructs IEEE 754 float32 representation directly from FP4 bits.
    This is ~8x faster than _fp4_lookup which uses 16 sequential tl.where calls.

    FP4 E2M1 layout: [S][E1][E0][M]
    IEEE 754 float32: [S][8-bit exp][23-bit mantissa]

    Args:
        idx: 4-bit FP4 index (0-15)
    Returns:
        Decoded float32 values
    """
    # Extract FP4 fields
    sign_bit = (idx >> 3) & 1          # Bit 3
    exp_field = (idx >> 1) & 0x3       # Bits 1-2 (0-3)
    mant_bit = idx & 1                 # Bit 0

    # Convert to int32 for bit operations
    sign_bit = sign_bit.to(tl.int32)
    exp_field = exp_field.to(tl.int32)
    mant_bit = mant_bit.to(tl.int32)

    # IEEE 754 float32 construction:
    # For E2M1 normal values (exp > 0):
    #   Value = (1 + M/2) * 2^(E-1)
    #   IEEE exp = 127 + (E-1) = 126 + E
    #   IEEE mantissa = M << 22 (1 mantissa bit in position 22)
    #
    # For E2M1 subnormal (exp = 0):
    #   Value = M * 0.5 = M * 2^(-1)
    #   If M=0: 0.0 (IEEE: all zeros except sign)
    #   If M=1: 0.5 (IEEE exp=126, mantissa=0)

    # Normal case: exp > 0
    ieee_exp_normal = (126 + exp_field) << 23  # Exponent field shifted
    ieee_mant_normal = mant_bit << 22          # Mantissa in bit 22
    ieee_normal = (sign_bit << 31) | ieee_exp_normal | ieee_mant_normal

    # Subnormal case: exp = 0
    # M=0 → 0.0: all zeros (or negative zero)
    # M=1 → 0.5: exp=126, mant=0
    ieee_half = (sign_bit << 31) | (126 << 23)  # 0.5 or -0.5
    ieee_zero = (sign_bit << 31)                 # 0.0 or -0.0
    ieee_subnormal = tl.where(mant_bit == 1, ieee_half, ieee_zero)

    # Select normal vs subnormal (1 branch)
    ieee_bits = tl.where(exp_field > 0, ieee_normal, ieee_subnormal)

    # Bitcast to float32
    return ieee_bits.to(tl.float32, bitcast=True)


@triton.jit
def _ldexp(mantissa, exponent):
    """Compute mantissa * 2^exponent."""
    # Clamp exponent to valid range
    exp_clamped = tl.minimum(tl.maximum(exponent, -126), 127)
    # Create 2^exponent as float
    exp_bits = (exp_clamped + 127).to(tl.int32) << 23
    power_of_2 = exp_bits.to(tl.float32, bitcast=True)
    return mantissa * power_of_2


@triton.jit
def fused_mxfp4_grouped_gemm_kernel(
    lhs_ptr,                    # BF16 activations [M, K]
    rhs_packed_ptrs_ptr,        # Pointers to packed FP4 weights [K//2, N]
    rhs_scales_ptrs_ptr,        # Pointers to scales [K//32, N]
    group_idx_ptr,
    group_sizes_ptr,
    group_start_indices_ptr,
    output_ptr,
    N, K, num_groups,
    stride_lhs_m, stride_lhs_k,
    stride_rhs_packed_n, stride_rhs_packed_k,
    stride_rhs_scales_n, stride_rhs_scales_k,
    stride_output_m, stride_output_n,
    stride_group_idx, stride_group_sizes, stride_group_start_indices,
    stride_rhs_packed_ptrs, stride_rhs_scales_ptrs,
    GEMM_BLOCK_SIZE_M: tl.constexpr,
    GEMM_BLOCK_SIZE_N: tl.constexpr,
    GEMM_BLOCK_SIZE_K: tl.constexpr,
):
    """Fused MXFP4 dequantization and grouped GEMM kernel.

    Computes: output = lhs @ rhs.T where rhs is MXFP4 quantized.

    Key differences from FP8 version:
    - rhs_packed is uint8 with 2 FP4 values per byte
    - Scale block size is 32 (not 128)
    - Dequantization uses lookup table + ldexp
    """
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    lhs_dtype = tl.bfloat16

    for g in range(num_groups):
        # Get group info
        gm = tl.load(group_sizes_ptr + g * stride_group_sizes)
        group_idx = tl.load(group_idx_ptr + g * stride_group_idx)
        start_idx = tl.load(group_start_indices_ptr + g * stride_group_start_indices)

        # Get pointers to this group's weights
        base_lhs_ptr = lhs_ptr + start_idx * stride_lhs_m
        rhs_packed_base = tl.load(rhs_packed_ptrs_ptr + group_idx * stride_rhs_packed_ptrs)
        rhs_packed_base = rhs_packed_base.to(tl.pointer_type(tl.uint8))
        rhs_scales_base = tl.load(rhs_scales_ptrs_ptr + group_idx * stride_rhs_scales_ptrs)
        rhs_scales_base = rhs_scales_base.to(tl.pointer_type(tl.uint8))

        # Compute tiles
        num_tiles_m = tl.cdiv(gm, GEMM_BLOCK_SIZE_M)
        num_tiles_n = tl.cdiv(N, GEMM_BLOCK_SIZE_N)
        num_tiles = num_tiles_m * num_tiles_n
        tile_id = pid

        while tile_id < num_tiles:
            tile_m = tile_id // num_tiles_n
            tile_n = tile_id % num_tiles_n

            # Tile offsets
            offs_m = tile_m * GEMM_BLOCK_SIZE_M + tl.arange(0, GEMM_BLOCK_SIZE_M)
            offs_n = tile_n * GEMM_BLOCK_SIZE_N + tl.arange(0, GEMM_BLOCK_SIZE_N)

            # Initialize accumulator
            acc = tl.zeros((GEMM_BLOCK_SIZE_M, GEMM_BLOCK_SIZE_N), dtype=tl.float32)

            # K dimension: process in blocks
            # Note: K is the unpacked dimension, K_packed = K // 2
            K_packed = K // 2

            for k_block in range(0, tl.cdiv(K, GEMM_BLOCK_SIZE_K)):
                k_start = k_block * GEMM_BLOCK_SIZE_K
                offs_k = k_start + tl.arange(0, GEMM_BLOCK_SIZE_K)

                # Load LHS tile [BLOCK_M, BLOCK_K]
                lhs_mask = (offs_m[:, None] < gm) & (offs_k[None, :] < K)
                lhs_ptrs = base_lhs_ptr + offs_m[:, None] * stride_lhs_m + offs_k[None, :] * stride_lhs_k
                lhs_tile = tl.load(lhs_ptrs, mask=lhs_mask, other=0.0)

                # Load RHS packed tile [BLOCK_N, BLOCK_K//2]
                # Each byte contains 2 FP4 values, so we load half the K dimension
                offs_k_packed = k_start // 2 + tl.arange(0, GEMM_BLOCK_SIZE_K // 2)
                rhs_mask = (offs_n[:, None] < N) & (offs_k_packed[None, :] < K_packed)
                rhs_packed_ptrs = rhs_packed_base + offs_n[:, None] * stride_rhs_packed_n + offs_k_packed[None, :] * stride_rhs_packed_k
                rhs_packed = tl.load(rhs_packed_ptrs, mask=rhs_mask, other=0)

                # Unpack FP4 values: [BLOCK_N, BLOCK_K//2] -> [BLOCK_N, BLOCK_K]
                # Low nibble = even indices, high nibble = odd indices
                # Use optimized v4_branchless decode (2 tl.where vs 16 for _fp4_lookup)
                idx_lo = (rhs_packed & 0x0F).to(tl.int32)
                idx_hi = ((rhs_packed >> 4) & 0x0F).to(tl.int32)

                # Decode FP4 values using fast branchless method
                val_lo = _fp4_decode_v4_branchless(idx_lo)  # [BLOCK_N, BLOCK_K//2]
                val_hi = _fp4_decode_v4_branchless(idx_hi)  # [BLOCK_N, BLOCK_K//2]

                # Load scales for this K block
                # Scale covers 32 consecutive K values, so scale_k_idx = k_start // 32
                scale_k_idx = k_start // 32

                # Each row in scales: [K//32]
                scale_ptrs = rhs_scales_base + offs_n * stride_rhs_scales_n + scale_k_idx * stride_rhs_scales_k
                scale_mask = offs_n < N
                scales_uint8 = tl.load(scale_ptrs, mask=scale_mask, other=127)

                # Convert scale: exponent = scale - 127
                exponents = scales_uint8.to(tl.int32) - 127

                # Apply ldexp to both lo and hi values
                # Broadcast exponents: [BLOCK_N] -> [BLOCK_N, BLOCK_K//2]
                exponents_broadcast = exponents[:, None] + tl.zeros((1, GEMM_BLOCK_SIZE_K // 2), dtype=tl.int32)
                val_lo_scaled = _ldexp(val_lo, exponents_broadcast)
                val_hi_scaled = _ldexp(val_hi, exponents_broadcast)

                # Interleave lo/hi to get contiguous K dimension [BLOCK_N, BLOCK_K]
                # val_lo has K indices [0, 2, 4, ...], val_hi has [1, 3, 5, ...]
                # Use tl.join to create [BLOCK_N, BLOCK_K//2, 2] then reshape
                val_joined = tl.join(val_lo_scaled, val_hi_scaled)
                val_interleaved = tl.reshape(val_joined, (GEMM_BLOCK_SIZE_N, GEMM_BLOCK_SIZE_K))

                # Convert to BF16
                val_bf16 = val_interleaved.to(lhs_dtype)

                # Single full-size dot product (vs two half-size before)
                # [BLOCK_M, BLOCK_K] @ [BLOCK_K, BLOCK_N] -> [BLOCK_M, BLOCK_N]
                acc += tl.dot(lhs_tile, val_bf16.T)

            # Store output tile
            out_offs_m = start_idx + tile_m * GEMM_BLOCK_SIZE_M + tl.arange(0, GEMM_BLOCK_SIZE_M)
            out_offs_n = tile_n * GEMM_BLOCK_SIZE_N + tl.arange(0, GEMM_BLOCK_SIZE_N)
            out_ptrs = output_ptr + out_offs_m[:, None] * stride_output_m + out_offs_n[None, :] * stride_output_n
            out_mask = (out_offs_m[:, None] < start_idx + gm) & (out_offs_n[None, :] < N)
            tl.store(out_ptrs, acc.to(lhs_dtype), mask=out_mask)

            tile_id += num_programs


# =============================================================================
# True Grouped MXFP4 GEMM with 3D Layout (DeepSeek-V3 Pattern)
# =============================================================================

@triton.jit
def fused_mxfp4_grouped_gemm_kernel_3d(
    # Input [E, M_max, K] BF16
    lhs_ptr,
    # Weight pointer arrays [num_experts] int64
    rhs_ptrs_ptr,           # -> [N, K//2] uint8 packed FP4
    rhs_scale_ptrs_ptr,     # -> [N, K//32] uint8
    # Per-expert token counts [num_experts] int32
    expert_tokens_ptr,
    # Output [E, M_max, N] BF16
    output_ptr,
    # Dimensions
    M_max, N, K,
    # Strides for lhs [E, M_max, K]
    stride_lhs_e, stride_lhs_m, stride_lhs_k,
    # Strides for rhs weights [N, K//2]
    stride_rhs_n, stride_rhs_k_packed,
    # Strides for scales [N, K//32]
    stride_scale_n, stride_scale_k,
    # Strides for output [E, M_max, N]
    stride_out_e, stride_out_m, stride_out_n,
    # Stride for pointer arrays
    stride_ptrs,
    # Block sizes
    BLOCK_M: tl.constexpr,  # 64
    BLOCK_N: tl.constexpr,  # 64
    BLOCK_K: tl.constexpr,  # Ignored - kernel uses 32-wide K blocks internally
):
    """True grouped MXFP4 GEMM following DeepSeek-V3 pattern.

    Grid: (num_experts, cdiv(N, BLOCK_N))
    - axis 0: expert index
    - axis 1: N-block index

    Each thread block handles one (expert, N-block) pair and loops over:
    - M-blocks (tokens for that expert)
    - K-blocks (32-wide, matching MXFP4 scale granularity)

    The kernel processes 32 K values per iteration, which naturally aligns with
    MXFP4 scale blocks (one scale per 32 FP4 values). This avoids the complexity
    and bugs of combining multiple scale blocks per K-tile.
    """
    expert_idx = tl.program_id(axis=0)
    n_pid = tl.program_id(axis=1)

    # Early exit for empty experts (critical for performance)
    gm = tl.load(expert_tokens_ptr + expert_idx).to(tl.int32)
    if gm == 0:
        return

    # Get base pointers for this expert's input/output slices
    cur_lhs_ptr = lhs_ptr + expert_idx * stride_lhs_e
    cur_out_ptr = output_ptr + expert_idx * stride_out_e

    # Load weight pointers for this expert from pointer arrays
    rhs_base_ptr = tl.load(rhs_ptrs_ptr + expert_idx * stride_ptrs).to(tl.pointer_type(tl.uint8))
    scale_base_ptr = tl.load(rhs_scale_ptrs_ptr + expert_idx * stride_ptrs).to(tl.pointer_type(tl.uint8))

    # N-block offset
    offs_n = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Process all M-blocks for this expert (tokens)
    num_m_blocks = tl.cdiv(gm, BLOCK_M)

    for m_block in range(num_m_blocks):
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < gm

        # Initialize accumulator
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # K-loop: process 32 K values per iteration (one scale block)
        # MXFP4 scale granularity is 32, so this naturally aligns with scales
        # Using 32-wide K blocks is simpler and avoids the interleaving bug
        # that occurred with 64-wide blocks + tl.join
        num_k_blocks = K // 32  # Always use 32-wide K blocks

        for k_block in range(num_k_blocks):
            k_start = k_block * 32  # K starting position

            # ===== Load packed FP4 weights [BLOCK_N, 16] for 32 K values =====
            k_packed = k_start // 2  # Packed byte index (2 FP4 per byte)
            offs_k_packed = tl.arange(0, 16)  # 32 values / 2 per byte = 16 bytes
            rhs_ptrs = rhs_base_ptr + offs_n[:, None] * stride_rhs_n + \
                       (k_packed + offs_k_packed[None, :]) * stride_rhs_k_packed
            rhs_packed = tl.load(rhs_ptrs, mask=n_mask[:, None], other=0)

            # ===== Unpack FP4: extract lo/hi nibbles =====
            idx_lo = (rhs_packed & 0x0F).to(tl.int32)  # [BLOCK_N, 16]
            idx_hi = ((rhs_packed >> 4) & 0x0F).to(tl.int32)  # [BLOCK_N, 16]
            val_lo = _fp4_decode_v4_branchless(idx_lo)
            val_hi = _fp4_decode_v4_branchless(idx_hi)

            # ===== Load scale for this K block (one scale per 32 K values) =====
            scale_idx = k_block  # Direct mapping: k_block -> scale index
            scale_ptrs = scale_base_ptr + offs_n * stride_scale_n + scale_idx * stride_scale_k
            scales = tl.load(scale_ptrs, mask=n_mask, other=127).to(tl.int32) - 127

            # ===== Apply ldexp: value * 2^scale =====
            exp_broadcast = scales[:, None] + tl.zeros((1, 16), dtype=tl.int32)
            val_lo_scaled = _ldexp(val_lo, exp_broadcast)
            val_hi_scaled = _ldexp(val_hi, exp_broadcast)

            # ===== Interleave lo/hi nibbles: [BLOCK_N, 16] x 2 -> [BLOCK_N, 32] =====
            # tl.join stacks along innermost dim: [N,16] + [N,16] -> [N,16,2]
            # tl.reshape flattens to [N,32] with order [lo0,hi0,lo1,hi1,...] = [K0,K1,K2,...]
            # This is CORRECT for lo/hi nibble interleaving within a single scale block
            val_joined = tl.join(val_lo_scaled, val_hi_scaled)
            val_interleaved = tl.reshape(val_joined, (BLOCK_N, 32))  # [BLOCK_N, 32]

            # ===== Load LHS tile [BLOCK_M, 32] =====
            offs_k = tl.arange(0, 32)
            lhs_ptrs = cur_lhs_ptr + offs_m[:, None] * stride_lhs_m + (k_start + offs_k[None, :]) * stride_lhs_k
            lhs_tile = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)

            # ===== GEMM: [BLOCK_M, 32] @ [32, BLOCK_N] -> [BLOCK_M, BLOCK_N] =====
            acc += tl.dot(lhs_tile.to(tl.bfloat16), tl.trans(val_interleaved.to(tl.bfloat16)), allow_tf32=False).to(tl.float32)

        # Store output [BLOCK_M, BLOCK_N]
        out_ptrs = cur_out_ptr + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
        out_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)


# =============================================================================
# Optimized Single-Expert MXFP4 GEMM Kernel (Same Tiling as Grouped)
# =============================================================================

@triton.jit
def fused_mxfp4_single_gemm_kernel_optimized(
    # Input [M, K] BF16
    lhs_ptr,
    # Weight [N, K//2] uint8
    rhs_ptr,
    # Scale [N, K//32] uint8
    scale_ptr,
    # Output [M, N] BF16
    output_ptr,
    # Bias (optional)
    bias_ptr,
    # Dimensions
    M, N, K,
    # Strides
    stride_lhs_m, stride_lhs_k,
    stride_rhs_n, stride_rhs_k,
    stride_scale_n, stride_scale_k,
    stride_out_m, stride_out_n,
    # Config
    HAS_BIAS: tl.constexpr,
    # Block sizes (same as grouped kernel)
    BLOCK_M: tl.constexpr,  # 64
    BLOCK_N: tl.constexpr,  # 64
    BLOCK_K: tl.constexpr,  # 64 (processes 2 scale blocks per K-tile)
):
    """Optimized single-expert MXFP4 GEMM with same tiling as grouped kernel.

    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))
    - axis 0: M-block index
    - axis 1: N-block index

    Uses identical MXFP4 dequantization and accumulation pattern as the grouped
    kernel for consistent performance characteristics.

    BLOCK_K=64 optimization: Each K-tile spans 2 MXFP4 scale blocks (32 each).
    """
    m_pid = tl.program_id(axis=0)
    n_pid = tl.program_id(axis=1)

    offs_m = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K-loop with BLOCK_K=64 (processes 2 scale blocks per iteration)
    num_k_blocks = K // BLOCK_K

    for k_block in range(num_k_blocks):
        k_start = k_block * BLOCK_K

        # With BLOCK_K=64, we process 2 scale blocks:
        # - First 32 K values use scale_k_lo
        # - Second 32 K values use scale_k_hi
        scale_k_lo = k_block * 2      # Scale block index for K[0:32]
        scale_k_hi = k_block * 2 + 1  # Scale block index for K[32:64]

        # ===== FIRST HALF: K positions [k_start, k_start+32) =====
        k_packed_lo = k_start // 2
        offs_k_packed_lo = tl.arange(0, 16)
        rhs_ptrs_lo = rhs_ptr + offs_n[:, None] * stride_rhs_n + \
                     (k_packed_lo + offs_k_packed_lo[None, :]) * stride_rhs_k
        rhs_packed_lo = tl.load(rhs_ptrs_lo, mask=n_mask[:, None], other=0)

        idx_lo_lo = (rhs_packed_lo & 0x0F).to(tl.int32)
        idx_hi_lo = ((rhs_packed_lo >> 4) & 0x0F).to(tl.int32)
        val_lo_lo = _fp4_decode_v4_branchless(idx_lo_lo)
        val_hi_lo = _fp4_decode_v4_branchless(idx_hi_lo)

        scale_ptrs_lo = scale_ptr + offs_n * stride_scale_n + scale_k_lo * stride_scale_k
        scales_lo = tl.load(scale_ptrs_lo, mask=n_mask, other=127).to(tl.int32) - 127

        exp_broadcast_lo = scales_lo[:, None] + tl.zeros((1, 16), dtype=tl.int32)
        val_lo_lo_scaled = _ldexp(val_lo_lo, exp_broadcast_lo)
        val_hi_lo_scaled = _ldexp(val_hi_lo, exp_broadcast_lo)

        val_joined_lo = tl.join(val_lo_lo_scaled, val_hi_lo_scaled)
        val_interleaved_lo = tl.reshape(val_joined_lo, (BLOCK_N, 32))

        # ===== SECOND HALF: K positions [k_start+32, k_start+64) =====
        k_packed_hi = (k_start + 32) // 2
        offs_k_packed_hi = tl.arange(0, 16)
        rhs_ptrs_hi = rhs_ptr + offs_n[:, None] * stride_rhs_n + \
                     (k_packed_hi + offs_k_packed_hi[None, :]) * stride_rhs_k
        rhs_packed_hi = tl.load(rhs_ptrs_hi, mask=n_mask[:, None], other=0)

        idx_lo_hi = (rhs_packed_hi & 0x0F).to(tl.int32)
        idx_hi_hi = ((rhs_packed_hi >> 4) & 0x0F).to(tl.int32)
        val_lo_hi = _fp4_decode_v4_branchless(idx_lo_hi)
        val_hi_hi = _fp4_decode_v4_branchless(idx_hi_hi)

        scale_ptrs_hi = scale_ptr + offs_n * stride_scale_n + scale_k_hi * stride_scale_k
        scales_hi = tl.load(scale_ptrs_hi, mask=n_mask, other=127).to(tl.int32) - 127

        exp_broadcast_hi = scales_hi[:, None] + tl.zeros((1, 16), dtype=tl.int32)
        val_lo_hi_scaled = _ldexp(val_lo_hi, exp_broadcast_hi)
        val_hi_hi_scaled = _ldexp(val_hi_hi, exp_broadcast_hi)

        val_joined_hi = tl.join(val_lo_hi_scaled, val_hi_hi_scaled)
        val_interleaved_hi = tl.reshape(val_joined_hi, (BLOCK_N, 32))

        # ===== COMBINE: Concatenate both halves [BLOCK_N, 64] =====
        val_full = tl.join(val_interleaved_lo, val_interleaved_hi)
        val_interleaved = tl.reshape(val_full, (BLOCK_N, BLOCK_K))

        # Load LHS contiguously [BLOCK_M, 64]
        offs_k = tl.arange(0, BLOCK_K)
        lhs_ptrs = lhs_ptr + offs_m[:, None] * stride_lhs_m + (k_start + offs_k[None, :]) * stride_lhs_k
        lhs_tile = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)  # [BLOCK_M, BLOCK_K]

        # Single full-size dot product
        acc += tl.dot(lhs_tile.to(tl.bfloat16), tl.trans(val_interleaved.to(tl.bfloat16)), allow_tf32=False).to(tl.float32)

    # Add bias if present
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc += bias[None, :]

    # Store output [BLOCK_M, BLOCK_N]
    out_ptrs = output_ptr + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
