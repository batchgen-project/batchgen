"""FP8 GEMM with manual and autotuned launchers."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def w8a8_gemm_kernel_optimized(
    # Pointers to matrices
    a_ptr, w_ptr, c_ptr,
    # Pointers to scales
    a_scale_ptr, w_scale_ptr,
    # Matrix dimensions
    M, N, K,
    # Quantization block sizes (compile-time)
    a_block_size: tl.constexpr,
    w_block_size_k: tl.constexpr,
    w_block_size_n: tl.constexpr,
    # Strides
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    stride_a_scale_m, stride_a_scale_k,
    stride_w_scale_n, stride_w_scale_k,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    High-performance FP8 GEMM: C = A @ W^T with blocked quantization.

    Key optimizations:
    - Single K-loop (no nested sub-blocking)
    - BLOCK_SIZE_K matches quantization block size
    - Optimal tile sizes for Hopper/Ampere
    - Efficient scale broadcasting
    """
    # Program ID with improved swizzling for L2 locality
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Block offsets
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Masks for boundary conditions
    mask_m = offs_am < M
    mask_n = offs_bn < N

    # FP32 accumulator for numerical stability
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # ===== SINGLE K-LOOP: Iterate over K dimension =====
    # CRITICAL: BLOCK_SIZE_K should equal quantization block size (128)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        offs_k = k_start + tl.arange(0, BLOCK_SIZE_K)
        mask_k = offs_k < K

        # ===== LOAD SCALES (once per K-block) =====
        # A scales: per-row, per-block along K
        a_k_block_idx = k_start // a_block_size
        a_scale_ptrs = a_scale_ptr + offs_am * stride_a_scale_m + a_k_block_idx * stride_a_scale_k
        a_scales = tl.load(a_scale_ptrs, mask=mask_m, other=1.0)

        # W scales: 2D blocking
        w_k_block_idx = k_start // w_block_size_k
        w_n_block_idx = offs_bn // w_block_size_n
        w_scale_ptrs = w_scale_ptr + w_n_block_idx * stride_w_scale_n + w_k_block_idx * stride_w_scale_k
        w_scales = tl.load(w_scale_ptrs, mask=mask_n, other=1.0)

        # ===== LOAD FP8 DATA =====
        # Pointers for this K-block
        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        w_ptrs = w_ptr + (offs_bn[:, None] * stride_wn + offs_k[None, :] * stride_wk)

        # Load with boundary masking
        a_mask = mask_m[:, None] & mask_k[None, :]
        w_mask = mask_n[:, None] & mask_k[None, :]

        a_fp8 = tl.load(a_ptrs, mask=a_mask, other=0.0)
        w_fp8 = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # ===== COMPUTE: FP8 matmul + scale =====
        # Matmul returns FP32, then multiply by scales
        # Broadcasting: a_scales [M] x w_scales [N] -> [M, N]
        partial = tl.dot(a_fp8, tl.trans(w_fp8), out_dtype=tl.float32)
        accumulator += partial * (a_scales[:, None] * w_scales[None, :])

    # ===== STORE OUTPUT =====
    # Convert to BF16 and write back
    c = accumulator.to(tl.bfloat16)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

    tl.store(c_ptrs, c, mask=c_mask)


def w8a8_gemm_autotune(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    a_block_size: int = 128,
    w_block_size_k: int = 128,
    w_block_size_n: int = 128,
) -> torch.Tensor:
    """
    High-performance quantized GEMM: C = A @ W^T

    Args:
        a: Activations [M, K] in fp8e4m3fn
        a_scale: Scales [M, ceil(K/a_block_size)] in fp32
        w: Weights [N, K] in fp8e4m3fn
        w_scale: Scales [ceil(N/w_block_size_n), ceil(K/w_block_size_k)] in fp32

    Returns:
        Output [M, N] in bfloat16
    """
    # Validation
    assert a.dtype == torch.float8_e4m3fn
    assert w.dtype == torch.float8_e4m3fn
    assert a_scale.dtype == torch.float32
    assert w_scale.dtype == torch.float32
    assert a.is_contiguous() and w.is_contiguous()

    M, K = a.shape
    N, K_w = w.shape
    assert K == K_w

    # Validate scale shapes
    expected_a_scale = (M, math.ceil(K / a_block_size))
    expected_w_scale = (math.ceil(N / w_block_size_n), math.ceil(K / w_block_size_k))
    assert a_scale.shape == expected_a_scale, f"Expected {expected_a_scale}, got {a_scale.shape}"
    assert w_scale.shape == expected_w_scale, f"Expected {expected_w_scale}, got {w_scale.shape}"

    # Allocate output
    c = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)

    # Auto-tune configurations based on problem size
    configs = [
        # For large matrices (M, N > 1024)
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),

        # For medium matrices
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=4),

        # For small M or N
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 4}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 4}, num_stages=5, num_warps=2),
    ]

    # Key function for auto-tuning
    key = ['M', 'N', 'K']

    @triton.autotune(configs=configs, key=key)
    @triton.jit
    def kernel_wrapper(
        a_ptr, w_ptr, c_ptr,
        a_scale_ptr, w_scale_ptr,
        M, N, K,
        a_block_size: tl.constexpr,
        w_block_size_k: tl.constexpr,
        w_block_size_n: tl.constexpr,
        stride_am, stride_ak,
        stride_wn, stride_wk,
        stride_cm, stride_cn,
        stride_a_scale_m, stride_a_scale_k,
        stride_w_scale_n, stride_w_scale_k,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        w8a8_gemm_kernel_optimized(
            a_ptr, w_ptr, c_ptr,
            a_scale_ptr, w_scale_ptr,
            M, N, K,
            a_block_size, w_block_size_k, w_block_size_n,
            stride_am, stride_ak,
            stride_wn, stride_wk,
            stride_cm, stride_cn,
            stride_a_scale_m, stride_a_scale_k,
            stride_w_scale_n, stride_w_scale_k,
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M,
        )

    # Grid configuration
    def grid(META):
        return (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),)

    # Launch kernel
    kernel_wrapper[grid](
        a, w, c,
        a_scale, w_scale,
        M, N, K,
        a_block_size, w_block_size_k, w_block_size_n,
        a.stride(0), a.stride(1),
        w.stride(0), w.stride(1),
        c.stride(0), c.stride(1),
        a_scale.stride(0), a_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
    )

    return c


# ===== MANUAL TUNING VERSION (if auto-tune overhead is too high) =====
def w8a8_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    a_block_size: int = 128,
    w_block_size_k: int = 128,
    w_block_size_n: int = 128,
) -> torch.Tensor:
    """Manual tuning for production use after finding best config."""
    M, K = a.shape
    N = w.shape[0]

    c = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)

    # Choose config based on problem size
    if M >= 1024 and N >= 1024:
        # Large matrices: maximize throughput
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 256, 128
        GROUP_M = 8
        num_warps, num_stages = 8, 4
    elif M < 128 or N < 128:
        # Skinny matrices: optimize for small dimensions
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 128
        GROUP_M = 4
        num_warps, num_stages = 4, 4
    else:
        # Medium matrices: balanced config
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 128
        GROUP_M = 8
        num_warps, num_stages = 4, 5

    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    w8a8_gemm_kernel_optimized[grid](
        a, w, c,
        a_scale, w_scale,
        M, N, K,
        a_block_size, w_block_size_k, w_block_size_n,
        a.stride(0), a.stride(1),
        w.stride(0), w.stride(1),
        c.stride(0), c.stride(1),
        a_scale.stride(0), a_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_M,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return c
