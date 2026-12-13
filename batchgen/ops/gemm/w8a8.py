"""W8A8 GEMM entry points and standalone correctness and profiling helpers."""

import logging
import math
import time

import torch

from batchgen_kernels.triton.w8a8 import (
    w8a8_gemm,
    w8a8_gemm_autotune,
    w8a8_gemm_kernel_optimized,
)


__all__ = [
    "w8a8_gemm", "w8a8_gemm_autotune", "w8a8_gemm_kernel_optimized",
    "test_w8a8_gemm", "benchmark_w8a8_gemm", "benchmark_suite", "profile_kernel_details",
]

logger = logging.getLogger(__name__)


def _sample_inputs(M, N, K):
    """Generate FP8 tensors with per-row activation and per-tile weight scales."""
    device = torch.device('cuda')
    a_block_size = 128
    w_block_size_k = 128
    w_block_size_n = 128

    # Create random FP8 tensors
    a = torch.randn(M, K, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w = torch.randn(N, K, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    # Create scales
    a_scale = torch.rand(M, math.ceil(K / a_block_size), device=device, dtype=torch.float32) * 0.1
    w_scale = torch.rand(
        math.ceil(N / w_block_size_n),
        math.ceil(K / w_block_size_k),
        device=device,
        dtype=torch.float32
    ) * 0.1

    return a, a_scale, w, w_scale


def test_w8a8_gemm():
    """Test the kernel with sample data."""
    torch.manual_seed(0)
    c = w8a8_gemm(*_sample_inputs(4096, 4096, 4096))

    logger.info("Output shape: %s", c.shape)
    logger.info("Output dtype: %s", c.dtype)
    logger.info("Output range: [%.4f, %.4f]", c.min().item(), c.max().item())
    return c


def benchmark_w8a8_gemm(M, N, K, warmup=10, iters=100, *, peak_tflops=None):
    """Time two runs of the same kernel. Efficiency needs a supplied FP8 peak.

    Historical original/optimized and speedup keys denote repeat timings
    and their ratio, not a comparison of different implementations.
    """
    if peak_tflops is not None and (not math.isfinite(peak_tflops) or peak_tflops <= 0):
        raise ValueError("peak_tflops must be finite and positive")
    a_fp8, a_scale, w_fp8, w_scale = _sample_inputs(M, N, K)

    # Warmup
    for _ in range(warmup):
        _ = w8a8_gemm(a_fp8, a_scale, w_fp8, w_scale)
    torch.cuda.synchronize()

    # First timing
    start = time.perf_counter()
    for _ in range(iters):
        c_original = w8a8_gemm(a_fp8, a_scale, w_fp8, w_scale)
    torch.cuda.synchronize()
    time_original = (time.perf_counter() - start) / iters

    # Repeat the warmup
    for _ in range(warmup):
        _ = w8a8_gemm(a_fp8, a_scale, w_fp8, w_scale)
    torch.cuda.synchronize()

    # Second timing
    start = time.perf_counter()
    for _ in range(iters):
        c_optimized = w8a8_gemm(a_fp8, a_scale, w_fp8, w_scale)
    torch.cuda.synchronize()
    time_optimized = (time.perf_counter() - start) / iters

    # Calculate FLOPS (FP8 GEMM)
    # C = A @ W^T requires 2*M*N*K operations
    flops = 2 * M * N * K
    tflops_original = (flops / time_original) / 1e12
    tflops_optimized = (flops / time_optimized) / 1e12

    efficiency_optimized = None
    if peak_tflops is not None:
        efficiency_optimized = (tflops_optimized / peak_tflops) * 100

    max_diff = (c_original - c_optimized).abs().max().item()
    logger.info("W8A8 GEMM M=%d N=%d K=%d on %s", M, N, K, torch.cuda.get_device_name())
    logger.info("First run: %.3f ms, %.2f TFLOPS", time_original * 1000, tflops_original)
    logger.info("Repeat: %.3f ms, %.2f TFLOPS", time_optimized * 1000, tflops_optimized)
    if peak_tflops is not None:
        logger.info("Repeat efficiency: %.1f%% of %.1f TFLOPS", efficiency_optimized, peak_tflops)
    logger.info("Max difference between runs: %.2e", max_diff)

    return {
        'time_original': time_original,
        'time_optimized': time_optimized,
        'tflops_original': tflops_original,
        'tflops_optimized': tflops_optimized,
        'speedup': time_original / time_optimized,
        'efficiency': efficiency_optimized,
    }


def benchmark_suite(*, peak_tflops=None):
    """Run comprehensive benchmark suite."""

    # Test cases covering different matrix shapes
    test_cases = [
        # (M, N, K, Description)
        (1024, 1024, 1024, "Square 1K"),
        (2048, 2048, 2048, "Square 2K"),
        (4096, 4096, 4096, "Square 4K"),
        (8192, 8192, 1536, "LLM: q_proj (Llama 70B)"),
        (8192, 28672, 1536, "LLM: mlp_up (Llama 70B)"),
        (8192, 8192, 7168, "LLM: mlp_down"),
        (1, 4096, 4096, "Batch=1 inference"),
        (128, 4096, 4096, "Small batch"),
        (16384, 4096, 1536, "Large batch"),
    ]

    results = []
    for M, N, K, desc in test_cases:
        logger.info("%s", desc)
        result = benchmark_w8a8_gemm(M, N, K, warmup=5, iters=50, peak_tflops=peak_tflops)
        results.append((M, N, K, result))

    for M, N, K, result in results:
        logger.info("%dx%dx%d repeat: %.2f TFLOPS", M, N, K, result["tflops_optimized"])


def profile_kernel_details():
    """
    Profile kernel with Nsight Compute metrics.

    Run with: ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed python script.py
    """
    M, N, K = 4096, 4096, 4096

    a_fp8, a_scale, w_fp8, w_scale = _sample_inputs(M, N, K)

    # Single run for profiling
    torch.cuda.cudart().cudaProfilerStart()
    w8a8_gemm(a_fp8, a_scale, w_fp8, w_scale)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    logger.info("Profiling complete. Check ncu output for detailed metrics:")
    logger.info("- sm__throughput.avg.pct_of_peak_sustained_elapsed")
    logger.info("- smsp__sass_thread_inst_executed_op_fadd_pred_on.sum (FP8 ops)")
    logger.info("- l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum (Global memory loads)")
    logger.info("- smsp__warps_launched.sum (Warp count)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_w8a8_gemm()
    # Quick test
    logger.info("Running quick benchmark...")
    benchmark_w8a8_gemm(2048, 2048, 2048, warmup=5, iters=20)
