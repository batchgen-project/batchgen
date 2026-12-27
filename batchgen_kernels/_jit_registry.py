"""JIT compilation registry for dev mode.

Maps module_name -> {sources, nvcc_flags, cxx_flags, include_dirs}
with paths relative to the batchgen_kernels package root.

This mirrors setup.py ext_modules. When adding a new CUDAExtension in
setup.py, add a corresponding entry here for JIT dev mode support.
"""

import torch

# Every capability the JIT dev lane supports, mapped to its exact SASS-only
# gencode target. The SM103/SM120 generic set mirrors the AOT lane; the SM100
# JIT lane also offers these portable kernels, beyond its smaller AOT wheel.
# Hopper compiles the 90a variant; Blackwell
# compiles the plain capability: architecture-specific targets are reserved
# for exclusive instructions, and no such Blackwell kernel is shipped
# (tests/contracts/test_kernel_arch_policy.py).
_GENCODE_TARGETS = {
    (9, 0): "arch=compute_90a,code=sm_90a",
    (10, 0): "arch=compute_100,code=sm_100",
    (10, 3): "arch=compute_103,code=sm_103",
    (12, 0): "arch=compute_120,code=sm_120",
}


def _active_capability():
    """Exact CUDA capability of the active device; unsupported ones fail fast."""
    if not torch.cuda.is_available():
        # CPU-only declaration tests still need to inspect the registry. The
        # runtime path always has a CUDA device before JIT compilation.
        return (9, 0)
    capability = tuple(torch.cuda.get_device_capability())
    if capability not in _GENCODE_TARGETS:
        raise RuntimeError(
            f"Unsupported CUDA compute capability {capability}; "
            "expected 9.0, 10.0, 10.3, or 12.0"
        )
    return capability


_CAPABILITY = _active_capability()

# Hopper-only kernels (wgmma.* / Hopper-TMA SASS that exists only as sm_90a):
# their gencode is a fixed architecture declaration, never retargeted to the
# active device. Always the explicit two-item gencode pair: the ``-arch=``
# shorthand lets torch append its own arch flags and emits a plain compute
# image that ptxas rejects for wgmma.*.
_SM90A_GENCODE = ["-gencode", "arch=compute_90a,code=sm_90a"]

# Architecture-generic extensions compile exactly the active capability.
# The generic set below must stay the union of setup.py's _sm80_extensions
# and its _SM103A_GENERIC_NAMES; everything else is Hopper-only.
_GENERIC_GENCODE = ["-gencode", _GENCODE_TARGETS[_CAPABILITY]]

# The Marlin v3 kernel path is Hopper-only; setup.py's sm103a and sm120 lanes disable it
# with this macro, and the JIT lane mirrors that on every non-Hopper device.
_MARLIN_V3_MACRO = (
    [] if _CAPABILITY == (9, 0) else ["-DBATCHGEN_DISABLE_MARLIN_V3"]
)


# C++ standard: Torch >= 2.15 headers require C++20; older lanes keep C++17.
_CXX_STD = "-std=c++17"
if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 15):
    _CXX_STD = "-std=c++20"

_SM90A_FLAGS = [
    _CXX_STD, *_SM90A_GENCODE, "-O3",
    "--ptxas-options=-v", "-lineinfo", "--threads", "4",
]

# Hadamard extensions: the flags the kernels were validated with.
_HADAMARD_NVCC_FLAGS = [
    "-O3", _CXX_STD, "--use_fast_math",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--threads", "4",
]


def get_registry():
    """Return JIT compilation config for all CUDA extensions."""
    return {
        # ── MoE kernels: SM90a WGMMA + their arch-generic companions ──

        "batchgen_kernels.moe._C_expert_mxfp4_wgmma": {
            "sources": ["src/moe/expert_mxfp4_wgmma.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_grouped_mxfp4_wgmma": {
            "sources": ["src/moe/grouped_mxfp4_wgmma.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_grouped_int4_wgmma": {
            "sources": ["src/moe/grouped_int4_wgmma_ext.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_single_expert_int4_wgmma": {
            "sources": ["src/moe/single_expert_int4_wgmma.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_fused_int4_wgmma_grouped": {
            "sources": ["src/moe/fused_int4_wgmma_grouped.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_marlin_grouped_gemm": {
            "sources": ["src/moe/marlin_grouped_gemm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_GENERIC_GENCODE,
                "--use_fast_math", "-lineinfo",
                "-DUSE_BF16_COMPUTE",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
                *_MARLIN_V3_MACRO,
            ],
        },
        "batchgen_kernels.moe._C_fp8_blockwise_gemm": {
            "sources": ["src/moe/fp8_blockwise/fp8_blockwise_gemm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_SM90A_GENCODE,
                "-lineinfo", "--expt-relaxed-constexpr",
                "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                "-DNDEBUG", "-Xptxas=-v",
                "--threads", "4",
            ],
            "include_dirs": ["3rd/cutlass/include", "."],
        },
        "batchgen_kernels.moe._C_fp8_blockwise_ops": {
            "sources": ["src/moe/fp8_blockwise/fp8_blockwise_ops.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_GENERIC_GENCODE,
                "-lineinfo", "--threads", "4",
            ],
        },
        "batchgen_kernels.moe._C_marlin_transform": {
            "sources": ["src/moe/marlin_transform_kernel.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_SM90A_GENCODE,
                "--use_fast_math", "--threads", "4",
            ],
        },
        "batchgen_kernels.attention._C_qkv_wgmma": {
            "sources": ["src/attention/qkv_wgmma.cu"],
            "nvcc_flags": _SM90A_FLAGS,
        },
        "batchgen_kernels.moe._C_routing": {
            "sources": [
                "src/moe/routing/routing_extension.cc",
                "src/moe/routing/gate_topk_softmax.cu",
                "src/moe/routing/dispatch_count_gather.cu",
                "src/moe/routing/reduce_weighted_scatter.cu",
                "src/moe/routing/router_epilogue.cu",
                "src/moe/routing/gate_sigmoid_topk.cu",
                "src/moe/routing/glm5_router_gemm.cu",
            ],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_GENERIC_GENCODE,
                "--threads", "4",
            ],
        },
        "batchgen_kernels.moe._C_routing_wgmma": {
            "sources": [
                "src/moe/routing/fused_gate_extension.cc",
                "src/moe/routing/fused_gate.cu",
                "src/moe/routing/gate_topk_softmax.cu",
            ],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_SM90A_GENCODE,
                "--threads", "4",
            ],
        },
        "batchgen_kernels.moe._C_dispatch_scatter_3d": {
            "sources": ["src/moe/dispatch_scatter_3d.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        # Only the 4-stage pipeline is built (see setup.py).
        "batchgen_kernels.moe._C_fp8_wgmma_grouped_gemm": {
            "sources": ["src/moe/fp8_wgmma_grouped_gemm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_SM90A_GENCODE,
                "--ptxas-options=-v", "-lineinfo",
                "-DNUM_STAGES=4",
                "--threads", "4",
            ],
        },
        "batchgen_kernels.moe._C_fp8_wgmma_quant_ops": {
            "sources": ["src/moe/fp8_wgmma_quant_ops.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_SM90A_GENCODE,
                "--ptxas-options=-v", "-lineinfo",
                "--threads", "4",
            ],
        },

        # ── SM80+ universal kernels ──

        "batchgen_kernels.attention._C_fused_ops": {
            "sources": [
                "src/attention/csrc/attention_extension.cc",
                "src/attention/csrc/rmsnorm.cu",
                "src/attention/csrc/rope.cu",
                "src/attention/csrc/qkv_split.cu",
            ],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        # NEW version beside _C_fused_ops' add_rmsnorm_bf16_6144_kernel (which
        # stays compiled and selectable). Flags mirror _C_fused_ops exactly:
        # the BF16 half is that kernel verbatim and must keep its bytes.
        "batchgen_kernels.attention._C_add_rmsnorm_fp8_quant": {
            "sources": ["src/attention/csrc/add_rmsnorm_fp8_quant.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_add_rmsnorm_fp8_quant_ue8m0": {
            "sources": ["src/attention/csrc/add_rmsnorm_fp8_quant_ue8m0.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.conv1d._C_causal_conv1d": {
            "sources": ["src/conv1d/causal_conv1d.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.common._C_situ_and_mul": {
            "sources": ["src/common/situ_and_mul.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.conv1d._C_kda_qkv_conv1d": {
            "sources": ["src/conv1d/kda_qkv_conv1d.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_strided_gated_rmsnorm": {
            "sources": ["src/attention/strided_gated_rmsnorm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_attn_res_rmsnorm": {
            "sources": ["src/attention/attn_res_rmsnorm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_attn_res_allreduce_nvlink": {
            "sources": ["src/attention/attn_res_allreduce_nvlink.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.moe._C_mxfp4_dequant_cute": {
            "sources": ["src/moe/mxfp4_dequant_cute.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", "-lineinfo",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.moe._C_mxfp4_dequant": {
            "sources": ["src/moe/mxfp4_dequant.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", "-lineinfo",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.common._C_rmsnorm": {
            "sources": ["src/common/rmsnorm.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.common._C_cuda_rmsnorm": {
            "sources": ["src/common/cuda_rmsnorm.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        # NEW kernel beside the common ops (GLM-5 decode criticality probe).
        # Mirrors setup.py: plain SM80 flags, no --use_fast_math.
        "batchgen_kernels.common._C_spin_delay": {
            "sources": ["src/common/spin_delay.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.common._C_mgn_ops": {
            "sources": [
                "src/moe/mgn/mgn_extension.cc",
                "src/moe/mgn/fused_moe_token_dispatch.cu",
                "src/moe/mgn/moe_fused_gate.cu",
                "src/moe/mgn/expert_bin_count.cu",
                "src/moe/mgn/rmsnorm.cu",
            ],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
            "include_dirs": ["src/moe/mgn", "3rd/cutlass/include"],
        },

        # ── AOT MLA attention kernels (arch-generic) ──

        "batchgen_kernels.attention._C_fused_kv_norm_rope": {
            "sources": ["src/attention/fused_kv_norm_rope_cache.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_GENERIC_GENCODE,
                "--threads", "4",
            ],
        },
        "batchgen_kernels.attention._C_fused_q_absorb": {
            "sources": ["src/attention/fused_q_absorb.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_GENERIC_GENCODE,
                "--threads", "4",
            ],
        },
        "batchgen_kernels.attention._C_fused_q_split": {
            "sources": ["src/attention/fused_q_split.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_GENERIC_GENCODE,
                "--threads", "4",
            ],
        },
        # No --use_fast_math here either: byte-exact quantization (see setup.py).
        "batchgen_kernels.attention._C_fused_indexer_k_write_fp8": {
            "sources": ["src/attention/fused_indexer_k_write_fp8.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                *_GENERIC_GENCODE,
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ],
        },
        "batchgen_kernels.attention._C_fused_indexer_k_norm_rope_write_fp8": {
            "sources": ["src/attention/fused_indexer_k_norm_rope_write_fp8.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                *_GENERIC_GENCODE,
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ],
        },
        "batchgen_kernels.attention._C_kda_fused_decode": {
            "sources": ["src/attention/kda_fused_decode.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                *_GENERIC_GENCODE,
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ],
        },

        # ── AOT DSA indexer projection (SM90a WGMMA) ──

        # Only the 4-stage pipeline exists; build_module() rejects others.
        "batchgen_kernels.attention._C_indexer_kv_proj_wgmma": {
            "sources": ["src/attention/indexer_kv_proj_wgmma.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD, *_SM90A_GENCODE,
                "--ptxas-options=-v", "-lineinfo",
                "-DNUM_STAGES=4",
                "--threads", "4",
            ],
        },

        # ── AOT DSA indexer kernels (SM80+, no WGMMA) ──

        "batchgen_kernels.attention._C_dcp_nvlink": {
            "sources": ["src/attention/dcp_nvlink.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_dsa_fast_topk": {
            "sources": ["src/attention/dsa_fast_topk.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.attention._C_fast_hadamard_transform": {
            "sources": [
                "src/attention/hadamard/hadamard_binding.cpp",
                "src/attention/hadamard/fast_hadamard_transform_cuda.cu",
            ],
            "nvcc_flags": _HADAMARD_NVCC_FLAGS + _GENERIC_GENCODE,
            "cxx_flags": ["-O3", _CXX_STD],
            "include_dirs": ["src/attention/hadamard"],
        },
        "batchgen_kernels.attention._C_fused_rope_hadamard": {
            "sources": [
                "src/attention/hadamard/fused_rope_hadamard_binding.cpp",
                "src/attention/hadamard/fused_rope_hadamard.cu",
            ],
            "nvcc_flags": _HADAMARD_NVCC_FLAGS + _GENERIC_GENCODE,
            "cxx_flags": ["-O3", _CXX_STD],
            "include_dirs": ["src/attention/hadamard"],
        },

        # ── AOT MoE token permutation (SM80+) ──

        "batchgen_kernels.moe._C_fused_moe_token_permutation": {
            "sources": ["src/moe/fused_moe_token_permutation.cu"],
            "nvcc_flags": [
                "-O3", "--use_fast_math", _CXX_STD,
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
        "batchgen_kernels.moe._C_prefill_nvls_rs": {
            "sources": ["src/moe/prefill_nvls_rs.cu"],
            "nvcc_flags": [
                "-O3", _CXX_STD,
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--threads", "4",
            ] + _GENERIC_GENCODE,
        },
    }
