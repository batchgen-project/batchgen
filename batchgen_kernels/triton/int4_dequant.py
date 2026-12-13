"""Offset-encoded INT4 weight dequantization."""

import triton
import triton.language as tl


@triton.jit
def int4_dequant_kernel_2d(
    packed_ptr,      # Input: uint8 packed INT4 values [M, n_packed]
    scales_ptr,      # Input: bf16 scales [M, n_scales]
    output_ptr,      # Output: dequantized bf16 values [M, n_output]
    n_packed,        # Number of packed bytes per row (K // 2)
    n_scales,        # Number of scales per row (K // 32)
    n_output,        # Number of output elements per row (K)
    stride_packed_row,   # Stride between rows in packed (n_packed)
    stride_scales_row,   # Stride between rows in scales (n_scales)
    stride_output_row,   # Stride between rows in output (n_output)
    BLOCK_SIZE: tl.constexpr,  # Packed bytes per thread block
):
    """Triton kernel for INT4 W4A16 dequantization with 2D grid.

    Grid: (num_col_blocks, num_rows)
    Each thread block processes BLOCK_SIZE packed bytes (2*BLOCK_SIZE INT4 values).

    Simpler than MXFP4 kernel:
    - No FP4 lookup table — simple sign-extend
    - No ldexp — direct bf16 multiply with bf16 scale
    """
    # 2D grid: pid_x = column block, pid_y = row
    pid_x = tl.program_id(0)  # Column block index
    pid_y = tl.program_id(1)  # Row index

    # Offsets within this row (in packed byte space)
    block_start = pid_x * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_packed

    # Calculate row offsets
    packed_row_offset = pid_y * stride_packed_row
    scales_row_offset = pid_y * stride_scales_row
    output_row_offset = pid_y * stride_output_row

    # Load packed bytes
    packed = tl.load(packed_ptr + packed_row_offset + offsets, mask=mask, other=0)
    packed = packed.to(tl.uint8)

    # Extract nibbles and apply offset encoding (compressed-tensors standard)
    lo = (packed & 0x0F).to(tl.int32) - 8
    hi = ((packed >> 4) & 0x0F).to(tl.int32) - 8

    # Convert to bf16 for scaling
    lo_bf16 = lo.to(tl.bfloat16)
    hi_bf16 = hi.to(tl.bfloat16)

    # Load scales (bf16 — simpler than MXFP4's uint8 exponent)
    # Both lo and hi from the same byte share the same scale,
    # since group_size=32 aligns with 16 packed bytes:
    #   lo at output pos 2*i → group (2*i)//32 = i//16
    #   hi at output pos 2*i+1 → group (2*i+1)//32 = i//16
    scale_idx = offsets // 16  # 16 packed bytes per group (32 elements / 2 per byte)
    scale_mask = scale_idx < n_scales

    scale_val = tl.load(scales_ptr + scales_row_offset + scale_idx,
                        mask=mask & scale_mask, other=0.0)
    scale_val = scale_val.to(tl.bfloat16)

    # Apply scale: dequantized = int4_value * scale
    result_lo = lo_bf16 * scale_val
    result_hi = hi_bf16 * scale_val

    # Store interleaved results
    # Output positions: 2*offset (even) and 2*offset+1 (odd)
    out_offsets_lo = offsets * 2
    out_offsets_hi = offsets * 2 + 1

    out_mask_lo = out_offsets_lo < n_output
    out_mask_hi = out_offsets_hi < n_output

    tl.store(output_ptr + output_row_offset + out_offsets_lo,
             result_lo, mask=mask & out_mask_lo)
    tl.store(output_ptr + output_row_offset + out_offsets_hi,
             result_hi, mask=mask & out_mask_hi)
