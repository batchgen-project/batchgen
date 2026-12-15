"""Blockwise activation quantization over a two-dimensional launch grid."""

import triton
import triton.language as tl
from batchgen_kernels.triton.ue8m0 import ue8m0_scale


@triton.jit
def act_quant_kernel_2d(
    x_ptr,
    y_ptr,
    scale_ptr,
    num_valid_tokens_ptr,
    M, N,
    eps: tl.constexpr,
    fp8_max: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_UE8M0: tl.constexpr = False,
    SCALE_STRIDE_M: tl.constexpr = 0,
    SCALE_STRIDE_B: tl.constexpr = 1,
):
    """
    2D Block Quantization Kernel.
    Treats input as (Rows, Cols) -> Quantizes row segments of size BLOCK_SIZE.
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # Calculate offsets
    row_start = x_ptr + pid_m * N
    block_start = pid_n * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    if HAS_VALID_TOKENS:
        num_valid_tokens = tl.load(num_valid_tokens_ptr)
        if pid_m >= num_valid_tokens:
            y_row_start = y_ptr + pid_m * N
            tl.store(y_row_start + offsets, tl.zeros([BLOCK_SIZE], dtype=tl.float32), mask=mask)
            scale_offset = pid_m * ((N + BLOCK_SIZE - 1) // BLOCK_SIZE) + pid_n
            if USE_UE8M0:
                scale_offset = pid_m * SCALE_STRIDE_M + pid_n * SCALE_STRIDE_B
            tl.store(scale_ptr + scale_offset, 1.0 if USE_UE8M0 else eps)
            return

    # Load block
    x = tl.load(row_start + offsets, mask=mask, other=0.0).to(tl.float32)

    # Compute scale (absmax)
    absmax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(absmax, eps) / fp8_max
    if USE_UE8M0:
        scale = ue8m0_scale(x, 0)

    # Quantize
    x_scaled = x / scale
    x_scaled = tl.minimum(x_scaled, fp8_max)
    x_scaled = tl.maximum(x_scaled, -fp8_max)

    # Store Quantized Data
    y = x_scaled.to(y_ptr.dtype.element_ty)
    y_row_start = y_ptr + pid_m * N
    tl.store(y_row_start + offsets, y, mask=mask)

    # Store Scale
    # Layout: (Rows, NumBlocks)
    scale_offset = pid_m * ((N + BLOCK_SIZE - 1) // BLOCK_SIZE) + pid_n
    if USE_UE8M0:
        scale_offset = pid_m * SCALE_STRIDE_M + pid_n * SCALE_STRIDE_B
    tl.store(scale_ptr + scale_offset, scale)
