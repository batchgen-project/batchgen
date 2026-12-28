"""Install batchgen_kernels — pre-compiled CUDA kernels for BatchGen.

The attention decode kernel ships as a pre-compiled .so (SM90a).
All other kernels are compiled from source at install time.

IMPORTANT: Must use --no-build-isolation to compile against the
installed PyTorch (build isolation installs a different torch version
whose headers may not match the runtime library).

Usage:
    pip install -e batchgen_kernels/ --no-build-isolation

Environment variables:
    MAX_JOBS        — parallel file compilation within one extension (default: cpu_count/2)
                      With `build_ext --parallel N`, N extensions build at once, each
                      with up to MAX_JOBS ninja jobs; lower MAX_JOBS accordingly.
    NVCC_THREADS    — parallelism within a single .cu file (default: 4)
    BUILD_ARCH      — "sm90a", "sm100", "sm103a", "sm120", or "all". Controls which arch kernels to build.
                      With GPUs visible it defaults to theirs and a value that builds no
                      device code for them is refused; "sm90a" without a GPU (_build_arch.py).
    BATCHGEN_KERNELS_DEV — "1" enables JIT fallback at runtime (not build-time)
"""

import copy
import os
import shutil
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_this_dir = os.path.dirname(os.path.abspath(__file__))
import torch

# BUILD_ARCH follows the visible GPUs (_build_arch.py). Exported so every later
# reader (_version.py's tag, the gating below) sees the resolved value.
sys.path.insert(0, _this_dir)
from _build_arch import BuildArchError, resolve_from_environment  # noqa: E402

try:
    _build_arch = resolve_from_environment()
except BuildArchError as _exc:
    raise SystemExit(f"batchgen_kernels setup: {_exc}") from None
os.environ["BUILD_ARCH"] = _build_arch
sys.stdout.write(f"[batchgen_kernels setup] BUILD_ARCH={_build_arch}\n")

# ── Version (single source of truth: _version.py) ──

def _get_version():
    version_file = os.path.join(_this_dir, "_version.py")
    ns = {"__file__": version_file}
    with open(version_file) as f:
        exec(f.read(), ns)
    return ns["__version_full__"]


# Force CXX11 ABI to match PyTorch (same approach as flash-attention)
torch._C._GLIBCXX_USE_CXX11_ABI = True

# Parallel compilation: MAX_JOBS controls number of files compiled in parallel
if not os.environ.get("MAX_JOBS"):
    os.environ["MAX_JOBS"] = str(max(1, os.cpu_count() // 2))

# nvcc --threads controls parallelism within a single .cu file
_nvcc_threads = os.getenv("NVCC_THREADS", "4")


# ── ccache / sccache integration ──

# ── CUDA_HOME auto-detection (for external users) ──

if not os.environ.get("CUDA_HOME"):
    _nvcc_path = shutil.which("nvcc")
    if _nvcc_path:
        os.environ["CUDA_HOME"] = os.path.dirname(os.path.dirname(_nvcc_path))
    else:
        raise RuntimeError(
            "CUDA toolkit not found. Set CUDA_HOME or ensure nvcc is on PATH.\n"
            "Example: export CUDA_HOME=/usr/local/cuda-12.8"
        )


def _setup_ccache():
    """Detect and configure ccache/sccache for faster incremental builds.

    CC must stay a plain compiler: torch passes it to nvcc as `-ccbin`, and
    nvcc cannot run "ccache gcc". nvcc itself is cached via PYTORCH_NVCC and
    scripts/cache_nvcc.sh, which rewrites torch's dependency flags for ccache.
    For reuse across checkouts, callers set CCACHE_BASEDIR to the checkout.
    """
    for tool in ("sccache", "ccache"):
        if shutil.which(tool):
            os.environ.setdefault("CXX", f"{tool} g++")
            nvcc = os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc")
            wrapper = os.path.join(_this_dir, "..", "scripts", "cache_nvcc.sh")
            if os.path.isfile(wrapper):  # absent when built outside the repo
                os.environ.setdefault("PYTORCH_NVCC", f"{wrapper} {tool} {nvcc}")
            print(f"[batchgen_kernels] Using {tool} for compilation cache")  # noqa: hygiene - build output
            return tool
    return None

_cache_tool = _setup_ccache()


# ── Architecture build gating ──
# BUILD_ARCH: "sm90a", "sm100", "sm103a", "sm120", "all". Resolved against the
# visible GPUs (_build_arch.py) before _version.py reads it for the version tag.

_build_sm90a = _build_arch in ("sm90a", "all")
_build_sm100 = _build_arch in ("sm100", "all")
_build_sm103a = _build_arch == "sm103a"
_build_sm120 = _build_arch == "sm120"

# ── Architecture flag sets ──

# Explicit -gencode (not bare -arch=sm_90a): bare -arch makes torch cpp_extension
# append its own arch flags (GPU-detection/TORCH_CUDA_ARCH_LIST based), which crashes
# on no-GPU hosts and adds a plain compute_90 pass that ptxas rejects for wgmma.*.
# C++ standard: Torch >= 2.14 headers require C++20; older lanes keep C++17.
import torch as _torch_for_std

_CXX_STD = "-std=c++17"
if tuple(int(x) for x in _torch_for_std.__version__.split("+")[0].split(".")[:2]) >= (2, 14):
    _CXX_STD = "-std=c++20"

_sm90a_flags = [_CXX_STD, "-gencode", "arch=compute_90a,code=sm_90a", "-O3", "--ptxas-options=-v",
                "-lineinfo", "--threads", _nvcc_threads]

if _build_arch == "sm90a":
    _sm80_gencode = ["-gencode", "arch=compute_90a,code=sm_90a"]
elif _build_arch == "sm100":
    _sm80_gencode = ["-gencode", "arch=compute_100,code=sm_100"]
elif _build_arch == "sm103a":
    _sm80_gencode = ["-gencode", "arch=compute_103,code=sm_103"]
elif _build_arch == "sm120":
    _sm80_gencode = ["-gencode", "arch=compute_120,code=sm_120"]
elif _build_arch == "all":
    _sm80_gencode = [
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_90,code=sm_90",
    ]
    # Add SM100 gencode if CUDA toolkit >= 12.8
    _cuda_version = getattr(torch.version, "cuda", None)
    if _cuda_version:
        _cuda_major, _cuda_minor = (int(x) for x in _cuda_version.split(".")[:2])
        if (_cuda_major, _cuda_minor) >= (12, 8):
            _sm80_gencode += ["-gencode", "arch=compute_100,code=sm_100"]
else:
    raise RuntimeError(
        f"Unsupported BUILD_ARCH={_build_arch!r}; expected sm90a, sm100, sm103a, sm120, or all"
    )



_sm80_flags = [_CXX_STD, "-O3", "--threads", _nvcc_threads] + _sm80_gencode

# ── Build extension list ──

_sm90a_extensions = [
    # ── SM90a WGMMA kernels ──

    # MoE WGMMA kernels (MXFP4)
    CUDAExtension(
        name="batchgen_kernels.moe._C_expert_mxfp4_wgmma",
        sources=["src/moe/expert_mxfp4_wgmma.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    CUDAExtension(
        name="batchgen_kernels.moe._C_grouped_mxfp4_wgmma",
        sources=["src/moe/grouped_mxfp4_wgmma.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    # Grouped INT4 WGMMA for K2.5 decode
    CUDAExtension(
        name="batchgen_kernels.moe._C_grouped_int4_wgmma",
        sources=["src/moe/grouped_int4_wgmma_ext.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    # Single-expert INT4 WGMMA
    CUDAExtension(
        name="batchgen_kernels.moe._C_single_expert_int4_wgmma",
        sources=["src/moe/single_expert_int4_wgmma.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    # Fused INT4 WGMMA grouped (K2.5 TMA-based, gate+up+SiLU + down)
    CUDAExtension(
        name="batchgen_kernels.moe._C_fused_int4_wgmma_grouped",
        sources=["src/moe/fused_int4_wgmma_grouped.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    # Marlin W4A16 grouped GEMM (gate+up+SiLU fused + down)
    CUDAExtension(
        name="batchgen_kernels.moe._C_marlin_grouped_gemm",
        sources=["src/moe/marlin_grouped_gemm.cu"],
        libraries=["cublas"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "-gencode", "arch=compute_90a,code=sm_90a",
                     "--use_fast_math", "-lineinfo",
                     "-DUSE_BF16_COMPUTE",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads],
        },
    ),
    # FP8 blockwise grouped GEMM (CuTe persistent, adaptive TileM)
    CUDAExtension(
        name="batchgen_kernels.moe._C_fp8_blockwise_gemm",
        sources=["src/moe/fp8_blockwise/fp8_blockwise_gemm.cu"],
        include_dirs=[os.path.join(_this_dir, "3rd/cutlass/include"),
                     _this_dir],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "-gencode", "arch=compute_90a,code=sm_90a",
                     "-lineinfo", "--expt-relaxed-constexpr",
                     "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                     "-DNDEBUG",
                     "-Xptxas=-v",
                     "--threads", _nvcc_threads],
        },
    ),
    # FP8 blockwise MoE pipeline ops (act_quant_3d, silu_mul_3d, fused_silu_quant_3d)
    CUDAExtension(
        name="batchgen_kernels.moe._C_fp8_blockwise_ops",
        sources=["src/moe/fp8_blockwise/fp8_blockwise_ops.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "-gencode", "arch=compute_90a,code=sm_90a",
                     "-lineinfo",
                     "--threads", _nvcc_threads],
        },
    ),
    # Marlin <-> WGMMA weight transform
    CUDAExtension(
        name="batchgen_kernels.moe._C_marlin_transform",
        sources=["src/moe/marlin_transform_kernel.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "-gencode", "arch=compute_90a,code=sm_90a",
                     "--use_fast_math",
                     "--threads", _nvcc_threads],
        },
    ),
    # QKV WGMMA fused projection
    CUDAExtension(
        name="batchgen_kernels.attention._C_qkv_wgmma",
        sources=["src/attention/qkv_wgmma.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm90a_flags},
    ),
    # Generic routing kernels; the WGMMA fused gate lives in its own
    # companion extension below so this module links on every supported
    # architecture.
    CUDAExtension(
        name="batchgen_kernels.moe._C_routing",
        sources=[
            "src/moe/routing/routing_extension.cc",
            "src/moe/routing/gate_topk_softmax.cu",
            "src/moe/routing/dispatch_count_gather.cu",
            "src/moe/routing/reduce_weighted_scatter.cu",
            "src/moe/routing/router_epilogue.cu",
            "src/moe/routing/gate_sigmoid_topk.cu",
            "src/moe/routing/glm5_router_gemm.cu",
        ],
        depends=["src/moe/routing/mxfp8_scale.cuh"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--threads", _nvcc_threads],
        },
    ),
    # SM90a-only fused routing gate companion (WGMMA).
    CUDAExtension(
        name="batchgen_kernels.moe._C_routing_wgmma",
        sources=[
            "src/moe/routing/fused_gate_extension.cc",
            "src/moe/routing/fused_gate.cu",
            "src/moe/routing/gate_topk_softmax.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--threads", _nvcc_threads],
        },
    ),
    # 3D dispatch scatter + reduce (strided MoE buffer)
    CUDAExtension(
        name="batchgen_kernels.moe._C_dispatch_scatter_3d",
        sources=["src/moe/dispatch_scatter_3d.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # FP8 WGMMA grouped MoE GEMM: fused gate+up (v8c) and down (v8b) with TMA
    # descriptor builders. Only the 4-stage pipeline is built.
    CUDAExtension(
        name="batchgen_kernels.moe._C_fp8_wgmma_grouped_gemm",
        sources=["src/moe/fp8_wgmma_grouped_gemm.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--ptxas-options=-v", "-lineinfo",
                     "-DNUM_STAGES=4",
                     "--threads", _nvcc_threads],
        },
    ),
    # FP8 quantization feeding the WGMMA grouped GEMM (act_quant_3d,
    # fused_silu_quant_3d), scales written in transposed [nk, E*mtp] layout.
    CUDAExtension(
        name="batchgen_kernels.moe._C_fp8_wgmma_quant_ops",
        sources=["src/moe/fp8_wgmma_quant_ops.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--ptxas-options=-v", "-lineinfo",
                     "--threads", _nvcc_threads],
        },
    ),
    # ── AOT MLA attention kernels (SM90a, BF16-only) ──

    # Fused RMSNorm + RoPE + cache write (KV + Q)
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_kv_norm_rope",
        sources=["src/attention/fused_kv_norm_rope_cache.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--threads", _nvcc_threads],
        },
    ),
    # Fused q_absorb GEMV + q_pe copy
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_q_absorb",
        sources=["src/attention/fused_q_absorb.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--threads", _nvcc_threads],
        },
    ),
    # Fused q_b split into q_nope + q_pe
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_q_split",
        sources=["src/attention/fused_q_split.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--threads", _nvcc_threads],
        },
    ),
    # Fused DSA indexer-K quantize (bf16 -> e4m3) + page-split cache write.
    # No --use_fast_math: the quantization is byte-exact against the torch
    # quantizer (and DeepGEMM's cast), and an approximate reciprocal/division
    # would move values across an e4m3 rounding boundary.
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_indexer_k_write_fp8",
        sources=["src/attention/fused_indexer_k_write_fp8.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads],
        },
    ),
    # Same byte-exact quantization contract, with the indexer-K LayerNorm,
    # RoPE and Hadamard folded in front of it: no --use_fast_math.
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_indexer_k_norm_rope_write_fp8",
        sources=["src/attention/fused_indexer_k_norm_rope_write_fp8.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads],
        },
    ),
    # Fused K3 KDA decode: short-conv update + recurrent delta rule + gated
    # RMSNorm.  The kernel is K3/SM90a-specific and is AOT-only at runtime.
    CUDAExtension(
        name="batchgen_kernels.attention._C_kda_fused_decode",
        sources=["src/attention/kda_fused_decode.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads],
        },
    ),
    # DSA indexer KV projection: FP8 WGMMA GEMM (TMA A+B) + RMSNorm. Only the
    # 4-stage pipeline is built; the wrapper rejects any other depth.
    CUDAExtension(
        name="batchgen_kernels.attention._C_indexer_kv_proj_wgmma",
        sources=["src/attention/indexer_kv_proj_wgmma.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-gencode", "arch=compute_90a,code=sm_90a",
                     "--ptxas-options=-v", "-lineinfo",
                     "-DNUM_STAGES=4",
                     "--threads", _nvcc_threads],
        },
    ),
]

_sm80_extensions = [
    # ── SM80+ universal kernels ──

    # Causal conv1d (KDA / mamba): varlen prefill + pooled-state decode update
    CUDAExtension(
        name="batchgen_kernels.conv1d._C_causal_conv1d",
        sources=["src/conv1d/causal_conv1d.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Vectorized token-major Q/K/V depthwise causal conv1d (width=4, SiLU, BF16).
    # No --use_fast_math: preserves exact FP32 FMA and IEEE round-to-nearest SiLU.
    CUDAExtension(
        name="batchgen_kernels.conv1d._C_kda_qkv_conv1d",
        sources=["src/conv1d/kda_qkv_conv1d.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Vectorized half-warp strided gated RMSNorm for KDA output (D=128 fast path
    # + generic warp-per-row path). No --use_fast_math for exact FP32 math.
    CUDAExtension(
        name="batchgen_kernels.attention._C_strided_gated_rmsnorm",
        sources=["src/attention/strided_gated_rmsnorm.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Vectorized SiTU-and-multiply activation (BF16 uint4 fast path + generic
    # BF16/FP16/FP32 path). No --use_fast_math for exact FP32 tanh/sigmoid.
    CUDAExtension(
        name="batchgen_kernels.common._C_situ_and_mul",
        sources=["src/common/situ_and_mul.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Attention fused ops (RMSNorm, RoPE, QKV split)
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_ops",
        sources=[
            "src/attention/csrc/attention_extension.cc",
            "src/attention/csrc/rmsnorm.cu",
            "src/attention/csrc/rope.cu",
            "src/attention/csrc/qkv_split.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Fused add+RMSNorm+FP8 quantize (hidden 6144) — NEW version beside
    # _C_fused_ops' add_rmsnorm_bf16_6144_kernel, which stays compiled and
    # selectable. Same nvcc flags as _C_fused_ops on purpose: the BF16 half is
    # that kernel verbatim, and its bytes must not move (no --use_fast_math).
    CUDAExtension(
        name="batchgen_kernels.attention._C_add_rmsnorm_fp8_quant",
        sources=["src/attention/csrc/add_rmsnorm_fp8_quant.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    CUDAExtension(
        name="batchgen_kernels.attention._C_add_rmsnorm_fp8_quant_ue8m0",
        sources=["src/attention/csrc/add_rmsnorm_fp8_quant_ue8m0.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Single-pass multi-warp Block-Attention-Residual + RMSNorm (PDL on SM90+)
    CUDAExtension(
        name="batchgen_kernels.attention._C_attn_res_rmsnorm",
        sources=["src/attention/attn_res_rmsnorm.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Graph-capturable 8-rank NVLink AllReduce + Block-Attention-Residual + RMSNorm
    CUDAExtension(
        name="batchgen_kernels.attention._C_attn_res_allreduce_nvlink",
        sources=["src/attention/attn_res_allreduce_nvlink.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # CuTe MXFP4 dequantization
    CUDAExtension(
        name="batchgen_kernels.moe._C_mxfp4_dequant_cute",
        sources=["src/moe/mxfp4_dequant_cute.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", "-lineinfo",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # MXFP4 dequant with shared memory LUT
    CUDAExtension(
        name="batchgen_kernels.moe._C_mxfp4_dequant",
        sources=["src/moe/mxfp4_dequant.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", "-lineinfo",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # RMSNorm (multi-dtype: BF16/FP16/FP32) — common
    CUDAExtension(
        name="batchgen_kernels.common._C_rmsnorm",
        sources=["src/common/rmsnorm.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--expt-relaxed-constexpr",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # CUDA RMSNorm + Add+RMSNorm (from cuda_rmsnorm.py)
    CUDAExtension(
        name="batchgen_kernels.common._C_cuda_rmsnorm",
        sources=["src/common/cuda_rmsnorm.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--expt-relaxed-constexpr",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Run-time-duration spin delay (GLM-5 decode criticality probe) — NEW
    # kernel, replaces nothing. No --use_fast_math: the kernel has no
    # floating-point math, and the flags stay the plain SM80 set.
    CUDAExtension(
        name="batchgen_kernels.common._C_spin_delay",
        sources=["src/common/spin_delay.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # MGN (MoE General Native) ops — token dispatch, fused gate, bincount, rmsnorm
    CUDAExtension(
        name="batchgen_kernels.common._C_mgn_ops",
        sources=[
            "src/moe/mgn/mgn_extension.cc",
            "src/moe/mgn/fused_moe_token_dispatch.cu",
            "src/moe/mgn/moe_fused_gate.cu",
            "src/moe/mgn/expert_bin_count.cu",
            "src/moe/mgn/rmsnorm.cu",
        ],
        include_dirs=[os.path.join(_this_dir, "src/moe/mgn"),
                     os.path.join(_this_dir, "3rd/cutlass/include")],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),

    # ── AOT MoE token permutation (SM80+, multi-dtype) ──

    CUDAExtension(
        name="batchgen_kernels.moe._C_fused_moe_token_permutation",
        sources=["src/moe/fused_moe_token_permutation.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),

    # AOT NVLS multicast BF16 prefill reduce-scatter (SM90+ multimem guarded)
    CUDAExtension(
        name="batchgen_kernels.moe._C_prefill_nvls_rs",
        sources=["src/moe/prefill_nvls_rs.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", _CXX_STD,
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),

    # ── AOT DSA indexer kernels (SM80+, no WGMMA) ──

    CUDAExtension(
        name="batchgen_kernels.attention._C_dcp_nvlink",
        sources=["src/attention/dcp_nvlink.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": _sm80_flags},
    ),

    # Radix top-2048 selector over indexer scores
    CUDAExtension(
        name="batchgen_kernels.attention._C_dsa_fast_topk",
        sources=["src/attention/dsa_fast_topk.cu"],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math", _CXX_STD,
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Fast Hadamard transform (Tri Dao, power-of-2 path)
    CUDAExtension(
        name="batchgen_kernels.attention._C_fast_hadamard_transform",
        sources=[
            "src/attention/hadamard/hadamard_binding.cpp",
            "src/attention/hadamard/fast_hadamard_transform_cuda.cu",
        ],
        include_dirs=[os.path.join(_this_dir, "src/attention/hadamard")],
        extra_compile_args={
            "cxx": ["-O3", _CXX_STD],
            "nvcc": ["-O3", _CXX_STD, "--use_fast_math",
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_HALF2_OPERATORS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--expt-relaxed-constexpr",
                     "--expt-extended-lambda",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
    # Fused interleaved RoPE + optional Hadamard (dim=128, bf16) with the
    # saturating e4m3 epilogue and the strided-source entry point
    CUDAExtension(
        name="batchgen_kernels.attention._C_fused_rope_hadamard",
        sources=[
            "src/attention/hadamard/fused_rope_hadamard_binding.cpp",
            "src/attention/hadamard/fused_rope_hadamard.cu",
        ],
        include_dirs=[os.path.join(_this_dir, "src/attention/hadamard")],
        extra_compile_args={
            "cxx": ["-O3", _CXX_STD],
            "nvcc": ["-O3", _CXX_STD, "--use_fast_math",
                     "-U__CUDA_NO_HALF_OPERATORS__",
                     "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_HALF2_OPERATORS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "--expt-relaxed-constexpr",
                     "--expt-extended-lambda",
                     "--threads", _nvcc_threads] + _sm80_gencode,
        },
    ),
]

# The generic CUDA extensions that historically lived in the SM90a list are
# also valid for Blackwell. Clone their declarations so sm103a and sm120 can
# retarget only their gencode without changing the Hopper build.
_SM103A_GENERIC_NAMES = frozenset({
    "batchgen_kernels.moe._C_fp8_blockwise_ops",
    "batchgen_kernels.moe._C_marlin_grouped_gemm",
    "batchgen_kernels.moe._C_routing",
    "batchgen_kernels.moe._C_dispatch_scatter_3d",
    "batchgen_kernels.attention._C_fused_kv_norm_rope",
    "batchgen_kernels.attention._C_fused_q_absorb",
    "batchgen_kernels.attention._C_fused_q_split",
    "batchgen_kernels.attention._C_fused_indexer_k_write_fp8",
    "batchgen_kernels.attention._C_fused_indexer_k_norm_rope_write_fp8",
    "batchgen_kernels.attention._C_kda_fused_decode",
})


def _clone_for_blackwell(extension, gencode):
    clone = copy.copy(extension)
    clone.sources = list(extension.sources)
    clone.extra_compile_args = {
        key: list(value) if isinstance(value, list) else value
        for key, value in extension.extra_compile_args.items()
    }
    nvcc = clone.extra_compile_args["nvcc"]
    retargeted = []
    index = 0
    while index < len(nvcc):
        flag = nvcc[index]
        if (flag == "-gencode" and index + 1 < len(nvcc)
                and nvcc[index + 1] == "arch=compute_90a,code=sm_90a"):
            retargeted.extend(gencode)
            index += 2
            continue
        retargeted.append(flag)
        index += 1
    if extension.name == "batchgen_kernels.moe._C_marlin_grouped_gemm":
        retargeted.append("-DBATCHGEN_DISABLE_MARLIN_V3")
    clone.extra_compile_args["nvcc"] = retargeted
    return clone


# Assemble final extension list based on build flags
_ext_modules = []
if _build_sm90a:
    _ext_modules.extend(_sm90a_extensions)
elif _build_sm103a or _build_sm120:
    _ext_modules.extend(
        _clone_for_blackwell(extension, _sm80_gencode)
        for extension in _sm90a_extensions
        if extension.name in _SM103A_GENERIC_NAMES
    )
else:
    print(f"[batchgen_kernels] BUILD_ARCH={_build_arch}: skipping SM90a-only kernels")
_ext_modules.extend(_sm80_extensions)

# tcgen05 block-scaled MMA (.scale_vec::1X) requires architecture-specific
# targets (sm_100a and the sm_103 arch target); family targets such as sm_100f
# are rejected by ptxas on newer CUDA toolkits. Registered in SM103A_ALLOWLIST
# in tests/contracts/test_kernel_arch_policy.py.
if _build_sm100 or _build_sm103a:
    _cuda = tuple(map(int, (torch.version.cuda or "0.0").split(".")[:2]))
    if _cuda < ((12, 9) if _build_sm103a else (12, 8)):
        if _build_arch != "all":
            raise RuntimeError(f"CUDA {torch.version.cuda} cannot build MXFP4 for {_build_arch}")
    else:
        _mxfp4_gencode = []
        if _build_sm100:
            _mxfp4_gencode += ["-gencode", "arch=compute_100a,code=sm_100a"]
        if _build_sm103a:
            _mxfp4_gencode += ["-gencode", "arch=compute_103a,code=sm_103a"]  # noqa: hygiene - tcgen05 block-scaled MMA
        _ext_modules.append(CUDAExtension(
            name="batchgen_kernels.moe._C_mxfp4_decode_sm100",
            sources=["src/moe/mxfp4_decode_sm100.cu"],
            depends=[
                "src/moe/mxfp4_decode/pdl.cuh",
                "src/moe/mxfp4_decode/persistent.cuh",
                "src/moe/mxfp4_decode/nvlink.cuh",
                "src/moe/mxfp4_decode/nvlink_attn_res.cuh",
                "src/moe/routing/mxfp8_scale.cuh",
                "src/moe/mxfp4_decode/tensor_core.cuh",
                "src/utils/cuda_tensormap_compat.cuh",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": [
                _CXX_STD, "-O3", "--threads", _nvcc_threads,
            ] + _mxfp4_gencode},
        ))

# Share the CUDA header resolver with op_builder (single source of truth).
# Loaded by file path because setup.py runs with batchgen_kernels/ as the
# working directory, so the package itself is not importable yet.
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "batchgen_kernels_cuda_include", os.path.join(_this_dir, "_cuda_include.py")
)
_cuda_include = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cuda_include)
_CUDA_WHEEL_INCLUDES = _cuda_include.cuda_wheel_include_paths()


class IsolatedBuildExtension(BuildExtension):
    """BuildExtension that is safe under `build_ext --parallel N`.

    torch writes each extension's ninja manifest to `<build_temp>/build.ninja`.
    setuptools builds parallel extensions on threads sharing one build_temp, so
    concurrent extensions overwrite each other's manifest
    (`build.ninja:38: expected '=', got newline`). Give every extension its own
    build_temp; serial builds keep the shared directory unchanged.
    """

    def build_extension(self, ext):
        for directory in _CUDA_WHEEL_INCLUDES:
            if directory not in ext.include_dirs:
                ext.include_dirs.append(directory)
        if not self.parallel:
            return super().build_extension(ext)
        worker = copy.copy(self)
        worker.build_temp = os.path.join(self.build_temp, ext.name)
        return super(IsolatedBuildExtension, worker).build_extension(ext)


setup(
    name="batchgen_kernels",
    version=_get_version(),
    description="Pre-compiled CUDA kernels for BatchGen inference",
    package_dir={
        "batchgen_kernels": ".",
        "batchgen_kernels.attention": "attention",
        "batchgen_kernels.attention.dsa": "attention/dsa",
        "batchgen_kernels.attention.dsa.indexer": "attention/dsa/indexer",
        "batchgen_kernels.moe": "moe",
        "batchgen_kernels.common": "common",
        "batchgen_kernels.conv1d": "conv1d",
        "batchgen_kernels.triton": "triton",
    },
    packages=["batchgen_kernels", "batchgen_kernels.attention",
              "batchgen_kernels.attention.dsa",
              "batchgen_kernels.attention.dsa.indexer",
              "batchgen_kernels.moe", "batchgen_kernels.common",
              "batchgen_kernels.conv1d", "batchgen_kernels.triton"],
    package_data={
        "batchgen_kernels.attention": ["_C_gqa_mha_decode_bf16*.so"],
    },
    ext_modules=_ext_modules,
    cmdclass={"build_ext": IsolatedBuildExtension},
    python_requires=">=3.11",
    # torch must be pre-installed (with correct CUDA variant, e.g. cu128).
    # Do NOT list it here — pip would pull the CPU-only version from PyPI.
    install_requires=[],
)
