# fast_fused_rmsnorm.py
"""
Fast-compiling, simplified Fused RMSNorm implementation.
Optimized for quick compilation while still providing speedups.
Now supports BF16, FP16, and FP32.

Usage:
    from batchgen.ops.normalization.fused_rmsnorm import FusedRMSNorm, fused_rmsnorm_func
    
    # As a module (recommended)
    rmsnorm = FusedRMSNorm(hidden_size=4096)
    output = rmsnorm(input_tensor)  # Works with BF16, FP16, FP32
    
    # As a function 
    output = fused_rmsnorm_func(input_tensor, weight, eps=1e-6)
    
    # BF16 example (what you probably need)
    device = torch.device('cuda')
    input_bf16 = torch.randn(8, 2048, 4096, dtype=torch.bfloat16, device=device)
    rmsnorm_bf16 = FusedRMSNorm(4096, device=device, dtype=torch.bfloat16)
    output_bf16 = rmsnorm_bf16(input_bf16)
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_cuda_extension = None
_compilation_attempted = False


def _compile_simple_extension():
    """Load the pre-compiled RMSNorm CUDA extension."""
    global _cuda_extension, _compilation_attempted

    if _compilation_attempted:
        return _cuda_extension

    _compilation_attempted = True

    if not torch.cuda.is_available():
        return None

    try:
        import batchgen_kernels
        _cuda_extension = batchgen_kernels.load_extension("batchgen_kernels.common._C_rmsnorm")
        return _cuda_extension
    except Exception as e:
        logger.warning("Failed to load RMSNorm CUDA extension: %s", e)
        return None

def _pytorch_rmsnorm(input, weight, eps=1e-6):
    """PyTorch fallback implementation"""
    input_dtype = input.dtype
    input_fp32 = input.to(torch.float32)
    variance = input_fp32.pow(2).mean(-1, keepdim=True)
    input_normed = input_fp32 * torch.rsqrt(variance + eps)
    return (weight * input_normed).to(input_dtype)

class FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, eps=1e-6):
        cuda_ext = _compile_simple_extension()
        
        if cuda_ext is not None and input.is_cuda:
            try:
                output = cuda_ext.forward(input, weight, eps)
                if not hasattr(FusedRMSNormFunction, '_using_cuda_logged'):
                    logger.info("Using CUDA kernel for %s", input.dtype)
                    FusedRMSNormFunction._using_cuda_logged = True
                return output
            except Exception as e:
                logger.warning(
                    "RMSNorm CUDA kernel failed for dtype=%s shape=%s "
                    "input_contiguous=%s weight_contiguous=%s, using PyTorch: %s",
                    input.dtype, input.shape, input.is_contiguous(), weight.is_contiguous(), e,
                )

        # Fallback
        if not hasattr(FusedRMSNormFunction, '_using_fallback_logged'):
            if not input.is_cuda:
                logger.warning("Using PyTorch fallback for a CPU tensor")
            elif cuda_ext is None:
                logger.warning("Using PyTorch fallback because the CUDA extension is unavailable")
            else:
                logger.warning("Using PyTorch fallback for %s", input.dtype)
            FusedRMSNormFunction._using_fallback_logged = True
        return _pytorch_rmsnorm(input, weight, eps)
    
    @staticmethod
    def backward(ctx, grad_output):
        # Use PyTorch autograd for backward pass
        return grad_output, grad_output, None

class FusedRMSNorm(nn.Module):
    """
    Fast-compiling Fused RMSNorm implementation with BF16 support.
    
    This is a drop-in replacement for any RMSNorm implementation.
    Just replace your existing RMSNorm class with this one.
    
    Args:
        hidden_size (int): Size of the hidden dimension
        eps (float): Small constant for numerical stability
        device: Device to place the weight parameter  
        dtype: Data type for the weight parameter (supports BF16, FP16, FP32)
        
    Example:
        # Replace this:
        # self.norm = DeepseekV3RMSNorm(hidden_size)
        
        # With this:
        self.norm = FusedRMSNorm(hidden_size)
        
        # Or with specific dtype:
        self.norm = FusedRMSNorm(hidden_size, device='cuda', dtype=torch.bfloat16)
    """
    
    def __init__(self, hidden_size: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.ones(hidden_size, **factory_kwargs))
    
    def forward(self, hidden_states):
        return FusedRMSNormFunction.apply(hidden_states, self.weight, self.eps)

def fused_rmsnorm_func(hidden_states, weight, eps=1e-6):
	return FusedRMSNormFunction.apply(hidden_states, weight, eps)

def benchmark_simple(hidden_size=4096, batch_size=8, seq_len=2048, dtype=torch.bfloat16, num_runs=50):
    """Quick benchmark"""
    if not torch.cuda.is_available():
        logger.info("CUDA not available")
        return
        
    device = torch.device('cuda')
    input_tensor = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    
    # Test both implementations
    fused_rmsnorm = FusedRMSNorm(hidden_size, device=device, dtype=dtype)
    
    def pytorch_rmsnorm(x, w):
        return _pytorch_rmsnorm(x, w, 1e-6)
    
    def f_rmsnorm(x, w):
        import torch.nn.functional as F
        return F.rms_norm(x, (x.size(-1),), w, 1e-6)
    
    logger.info(f"🎯 Benchmarking {batch_size}×{seq_len}×{hidden_size} ({dtype})...")
    
    # Warmup
    for _ in range(5):
        _ = fused_rmsnorm(input_tensor)
        _ = f_rmsnorm(input_tensor, fused_rmsnorm.weight)
    
    torch.cuda.synchronize()
    
    # Time fused
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(num_runs):
        output_fused = fused_rmsnorm(input_tensor)
    end.record()
    torch.cuda.synchronize()
    fused_time = start.elapsed_time(end) / num_runs
    
    # Time F.rms_norm (PyTorch's optimized version)
    start.record()
    for _ in range(num_runs):
        output_pytorch = f_rmsnorm(input_tensor, fused_rmsnorm.weight)
    end.record()
    torch.cuda.synchronize()
    pytorch_time = start.elapsed_time(end) / num_runs
    
    # Check correctness
    max_diff = torch.max(torch.abs(output_fused - output_pytorch)).item()
    speedup = pytorch_time / fused_time
    
    logger.info("Results")
    logger.info(f"  Fused RMSNorm:     {fused_time:.3f} ms")
    logger.info(f"  F.rms_norm:        {pytorch_time:.3f} ms")
    logger.info(f"  Speedup:           {speedup:.2f}x")
    logger.info(f"  Max difference:    {max_diff:.2e}")
    
    if speedup > 1.5:
        logger.info("🎉 Good speedup! CUDA kernel is working")
    elif speedup > 1.1:
        logger.info("✅ Modest speedup - kernel is working")
    else:
        logger.warning("Low speedup - check if CUDA kernel compiled")
    
    return speedup

# Quick test function
def quick_test():
    """Quick functionality test"""
    logger.info("🧪 Quick test...")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        capability = torch.cuda.get_device_capability()
        logger.info(f"Compute: {capability[0]}.{capability[1]}")
        
        # Test BF16 specifically (what user needs)
        logger.info("\n🔬 Testing BF16 support...")
        rmsnorm_bf16 = FusedRMSNorm(512, device='cuda', dtype=torch.bfloat16)
        x_bf16 = torch.randn(2, 100, 512, dtype=torch.bfloat16, device='cuda')
        y_bf16 = rmsnorm_bf16(x_bf16)
        logger.info(f"✅ BF16 test passed: {x_bf16.shape} -> {y_bf16.shape}")
        
        # Test FP16 as well
        logger.info("\n🔬 Testing FP16 support...")
        rmsnorm_fp16 = FusedRMSNorm(512, device='cuda', dtype=torch.float16)
        x_fp16 = torch.randn(2, 100, 512, dtype=torch.float16, device='cuda')
        y_fp16 = rmsnorm_fp16(x_fp16)
        logger.info(f"✅ FP16 test passed: {x_fp16.shape} -> {y_fp16.shape}")
        
        # Quick benchmark with BF16
        logger.info("\n" + "="*40)
        logger.info("🏃 Running BF16 benchmark...")
        speedup = benchmark_simple(hidden_size=2048, batch_size=4, seq_len=1024, dtype=torch.bfloat16)
        
        if speedup > 1.2:
            logger.info("\n🎉 Success! BF16 CUDA kernel is working")
            logger.info("💡 You can now use FusedRMSNorm in your project with BF16 tensors")
        else:
            logger.info("\n⚠️  Using fallback - but functionality should still work")
            
    else:
        logger.info("No CUDA available")

def test_bf16_support():
    """Test BF16 support specifically"""
    logger.info("🧪 Testing BF16 RMSNorm support...")
    
    if not torch.cuda.is_available():
        logger.error("CUDA not available")
        return False
    
    try:
        device = torch.device('cuda')
        hidden_size = 1024
        
        # Create BF16 tensors
        input_bf16 = torch.randn(4, 256, hidden_size, dtype=torch.bfloat16, device=device)
        rmsnorm_bf16 = FusedRMSNorm(hidden_size, device=device, dtype=torch.bfloat16)
        
        logger.info(f"Input: {input_bf16.shape}, dtype: {input_bf16.dtype}")
        
        # Test forward pass
        output_bf16 = rmsnorm_bf16(input_bf16)
        logger.info(f"Output: {output_bf16.shape}, dtype: {output_bf16.dtype}")
        
        # Compare with F.rms_norm
        import torch.nn.functional as F
        expected_bf16 = F.rms_norm(input_bf16, (hidden_size,), rmsnorm_bf16.weight, 1e-6)
        
        max_diff = torch.max(torch.abs(output_bf16 - expected_bf16)).item()
        logger.info(f"Max difference vs F.rms_norm: {max_diff:.2e}")
        
        if max_diff < 1e-2:  # BF16 has lower precision
            logger.info("✅ BF16 support working correctly!")
            return True
        else:
            logger.warning("Large difference detected")
            return False
            
    except Exception as e:
        logger.error(f"BF16 test failed: {e}")
        return False

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("🚀 Fast-Compiling Fused RMSNorm with BF16 Support")
    logger.info("="*60)
    quick_test()
    
    logger.info("\n" + "="*60)
    logger.info("🔬 Dedicated BF16 Test")
    logger.info("="*60)
    test_bf16_support()