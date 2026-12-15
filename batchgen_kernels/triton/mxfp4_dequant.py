"""MXFP4 weight dequantization with E8M0 scales."""

import triton
import triton.language as tl


@triton.jit
def mxfp4_dequant_kernel_2d(
    packed_ptr,      # Input: uint8 packed FP4 values [M, n_packed]
    scales_ptr,      # Input: uint8 scales [M, n_scales]
    output_ptr,      # Output: dequantized BF16 values [M, n_output]
    n_packed,        # Number of packed bytes per row (K // 2)
    n_scales,        # Number of scales per row (K // 32)
    n_output,        # Number of output elements per row (K)
    stride_packed_row,   # Stride between rows in packed (n_packed)
    stride_scales_row,   # Stride between rows in scales (n_scales)
    stride_output_row,   # Stride between rows in output (n_output)
    BLOCK_SIZE: tl.constexpr,  # Elements per thread block
):
    """Triton kernel for MXFP4 dequantization with 2D grid.

    Grid: (num_col_blocks, num_rows)
    Each thread block processes BLOCK_SIZE packed bytes (2*BLOCK_SIZE FP4 values).
    """
    # 2D grid: pid_x = column block, pid_y = row
    pid_x = tl.program_id(0)  # Column block index
    pid_y = tl.program_id(1)  # Row index

    # Offsets within this row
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

    # Extract nibbles
    idx_lo = (packed & 0x0F).to(tl.int32)
    idx_hi = ((packed >> 4) & 0x0F).to(tl.int32)

    # Low nibble values
    val_lo = _fp4_lookup(idx_lo)
    val_hi = _fp4_lookup(idx_hi)

    # Calculate scale indices for each output position
    # Each scale covers 32 FP4 values = 16 packed bytes
    scale_idx_lo = offsets // 16  # Scale for even output positions
    scale_idx_hi = (offsets * 2 + 1) // 32  # Scale for odd output positions

    # Load scales
    scale_mask_lo = scale_idx_lo < n_scales
    scale_mask_hi = scale_idx_hi < n_scales

    scales_lo = tl.load(scales_ptr + scales_row_offset + scale_idx_lo,
                        mask=mask & scale_mask_lo, other=0)
    scales_hi = tl.load(scales_ptr + scales_row_offset + scale_idx_hi,
                        mask=mask & scale_mask_hi, other=0)

    # Convert scales: exponent = scale_uint8 - 127
    exp_lo = scales_lo.to(tl.int32) - 127
    exp_hi = scales_hi.to(tl.int32) - 127

    # Apply ldexp: result = value * 2^exponent
    result_lo = _triton_ldexp(val_lo, exp_lo)
    result_hi = _triton_ldexp(val_hi, exp_hi)

    # Store interleaved results
    # Output positions: 2*offset (even) and 2*offset+1 (odd)
    out_offsets_lo = offsets * 2
    out_offsets_hi = offsets * 2 + 1

    out_mask_lo = out_offsets_lo < n_output
    out_mask_hi = out_offsets_hi < n_output

    tl.store(output_ptr + output_row_offset + out_offsets_lo,
             result_lo.to(tl.bfloat16), mask=mask & out_mask_lo)
    tl.store(output_ptr + output_row_offset + out_offsets_hi,
             result_hi.to(tl.bfloat16), mask=mask & out_mask_hi)


@triton.jit
def _fp4_lookup(idx):
    """Lookup FP4 value from index using conditional logic.

    FP4 table:
    0: 0.0,  1: 0.5,  2: 1.0,  3: 1.5,  4: 2.0,  5: 3.0,  6: 4.0,  7: 6.0
    8: -0.0, 9: -0.5, 10: -1.0, 11: -1.5, 12: -2.0, 13: -3.0, 14: -4.0, 15: -6.0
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
def _triton_ldexp(mantissa, exponent):
    """Compute mantissa * 2^exponent using bit manipulation.

    For float32: exponent is stored in bits 23-30 (biased by 127)
    ldexp(m, e) = m * 2^e
    """
    # Clamp exponent to valid range for float32
    exp_clamped = tl.minimum(tl.maximum(exponent, -126), 127)

    # Create 2^exponent as float
    # float32 bit layout: [sign(1)][exponent(8)][mantissa(23)]
    # To create 2^e: set exponent bits to (e + 127), mantissa = 0
    exp_bits = (exp_clamped + 127).to(tl.int32)
    exp_bits = exp_bits << 23
    power_of_2 = exp_bits.to(tl.float32, bitcast=True)

    return mantissa * power_of_2
