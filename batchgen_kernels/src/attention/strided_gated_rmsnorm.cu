// Copyright (c) 2025-2026 BatchGen Team
// Licensed under the Apache License, Version 2.0
//
// Vectorized CUDA C++ strided gated RMSNorm for Kimi KDA prefill output.
//
// Computes per (t, h) head row of length D:
//   inv = 1 / sqrt(mean(o[t, h, :]^2) + eps)
//   out[t, h, d] = bf16((o[t, h, d] * inv) * weight[d] * sigmoid(z[t, h, d]))
//
// where o and out are contiguous [T, H, D] BF16 (out may alias o in place),
// z is strided [T, H, D] BF16 with stride (stride_z_t, D, 1) (e.g. a view
// inside the [T, 49408] KDA projection slab), and weight is contiguous [D]
// (or [H, D]) in FP32 or BF16.
//
// Fast path (D == 128, 16-byte aligned pointers and 8-element aligned
// stride_z_t):
//   * 16 threads (half-warp) per head row, 8 BF16 elements (uint4) per thread.
//   * 2 heads per warp, 16 heads per 256-thread CTA.
//   * 4-step __shfl_xor_sync half-warp reduction — zero shared memory, zero
//     __syncthreads(), 100% coalesced 128-bit global loads/stores.
//   * Streaming 128-bit loads (ld.global.cs.v4.u32) for the dead z gate tensor
//     to avoid polluting L2 cache with one-use gate bytes, plus rsqrtf and
//     __frcp_rn(1.0f + expf(-g)) preserving IEEE expf(-g) for K7 parity.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace {

constexpr int kFastThreads = 256; // 16 half-warps = 16 head rows per CTA
constexpr int kFastRowsPerCta = kFastThreads / 16;
constexpr int kGenThreads = 256;  // 8 warps = 8 head rows per CTA
constexpr int kGenRowsPerCta = kGenThreads / 32;

__device__ __forceinline__ uint4 load_global_cs_u4(const uint4* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float in[8]) {
    uint4 out;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return out;
}

template <typename WeightT, bool PER_HEAD_WEIGHT>
__device__ __forceinline__ void load_weight_8(
    const WeightT* __restrict__ w_ptr,
    int64_t h,
    int half_lane,
    float w_out[8]
);

template <>
__device__ __forceinline__ void load_weight_8<float, false>(
    const float* __restrict__ w_ptr,
    int64_t /*h*/,
    int half_lane,
    float w_out[8]
) {
    const float4* wp = reinterpret_cast<const float4*>(w_ptr + half_lane * 8);
    const float4 a = __ldg(wp);
    const float4 b = __ldg(wp + 1);
    w_out[0] = a.x; w_out[1] = a.y; w_out[2] = a.z; w_out[3] = a.w;
    w_out[4] = b.x; w_out[5] = b.y; w_out[6] = b.z; w_out[7] = b.w;
}

template <>
__device__ __forceinline__ void load_weight_8<float, true>(
    const float* __restrict__ w_ptr,
    int64_t h,
    int half_lane,
    float w_out[8]
) {
    const float4* wp = reinterpret_cast<const float4*>(w_ptr + h * 128 + half_lane * 8);
    const float4 a = __ldg(wp);
    const float4 b = __ldg(wp + 1);
    w_out[0] = a.x; w_out[1] = a.y; w_out[2] = a.z; w_out[3] = a.w;
    w_out[4] = b.x; w_out[5] = b.y; w_out[6] = b.z; w_out[7] = b.w;
}

template <>
__device__ __forceinline__ void load_weight_8<__nv_bfloat16, false>(
    const __nv_bfloat16* __restrict__ w_ptr,
    int64_t /*h*/,
    int half_lane,
    float w_out[8]
) {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(w_ptr + half_lane * 8));
    unpack_u4_bf16(w_u4, w_out);
}

template <>
__device__ __forceinline__ void load_weight_8<__nv_bfloat16, true>(
    const __nv_bfloat16* __restrict__ w_ptr,
    int64_t h,
    int half_lane,
    float w_out[8]
) {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(w_ptr + h * 128 + half_lane * 8));
    unpack_u4_bf16(w_u4, w_out);
}

template <typename WeightT, bool PER_HEAD_WEIGHT>
__global__ void __launch_bounds__(kFastThreads, 4) strided_gated_rmsnorm_d128_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const WeightT* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t total_rows,
    int64_t H,
    int64_t stride_z_t,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kFastRowsPerCta + (threadIdx.x >> 4);
    if (row >= total_rows) {
        return;
    }
    const int half_lane = threadIdx.x & 15;
    const int64_t t = row / H;
    const int64_t h = row - t * H;

    const int64_t dense_off = row * 128 + half_lane * 8;
    const int64_t z_off = t * stride_z_t + h * 128 + half_lane * 8;

    const uint4 x_u4 = *reinterpret_cast<const uint4*>(o_ptr + dense_off);
    const uint4 g_u4 = load_global_cs_u4(reinterpret_cast<const uint4*>(z_ptr + z_off));

    float x[8], g[8], w[8];
    unpack_u4_bf16(x_u4, x);
    unpack_u4_bf16(g_u4, g);
    load_weight_8<WeightT, PER_HEAD_WEIGHT>(w_ptr, h, half_lane, w);

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss = fmaf(x[i], x[i], ss);
    }

    // Half-warp reduction: offsets 8, 4, 2, 1 stay strictly inside lanes 0..15 or 16..31.
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }

    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sig = __frcp_rn(1.0f + expf(-g[i]));
        y[i] = (x[i] * inv) * w[i] * sig;
    }

    *reinterpret_cast<uint4*>(out_ptr + dense_off) = pack_f32_to_u4_bf16(y);
}

template <typename WeightT, bool PER_HEAD_WEIGHT>
__global__ void __launch_bounds__(kGenThreads, 4) strided_gated_rmsnorm_generic_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const WeightT* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t total_rows,
    int64_t H,
    int64_t D,
    int64_t stride_z_t,
    float eps,
    bool can_vec8
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kGenRowsPerCta + (threadIdx.x >> 5);
    if (row >= total_rows) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int64_t t = row / H;
    const int64_t h = row - t * H;

    const __nv_bfloat16* x_row = o_ptr + row * D;
    const __nv_bfloat16* z_row = z_ptr + t * stride_z_t + h * D;
    __nv_bfloat16* out_row = out_ptr + row * D;
    const WeightT* w_row = PER_HEAD_WEIGHT ? (w_ptr + h * D) : w_ptr;

    float ss = 0.0f;
    if (can_vec8) {
        for (int64_t d = static_cast<int64_t>(lane) * 8; d < D; d += 256) {
            float x[8];
            unpack_u4_bf16(*reinterpret_cast<const uint4*>(x_row + d), x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ss = fmaf(x[i], x[i], ss);
            }
        }
    } else {
        for (int64_t d = lane; d < D; d += 32) {
            const float xv = __bfloat162float(x_row[d]);
            ss = fmaf(xv, xv, ss);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);

    if (can_vec8) {
        for (int64_t d = static_cast<int64_t>(lane) * 8; d < D; d += 256) {
            float x[8], g[8], y[8];
            unpack_u4_bf16(*reinterpret_cast<const uint4*>(x_row + d), x);
            unpack_u4_bf16(load_global_cs_u4(reinterpret_cast<const uint4*>(z_row + d)), g);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float wv;
                if constexpr (std::is_same_v<WeightT, float>) {
                    wv = __ldg(w_row + d + i);
                } else {
                    wv = __bfloat162float(__ldg(w_row + d + i));
                }
                const float sig = __frcp_rn(1.0f + expf(-g[i]));
                y[i] = (x[i] * inv) * wv * sig;
            }
            *reinterpret_cast<uint4*>(out_row + d) = pack_f32_to_u4_bf16(y);
        }
    } else {
        for (int64_t d = lane; d < D; d += 32) {
            const float xv = __bfloat162float(x_row[d]);
            const float gv = __bfloat162float(z_row[d]);
            float wv;
            if constexpr (std::is_same_v<WeightT, float>) {
                wv = w_row[d];
            } else {
                wv = __bfloat162float(w_row[d]);
            }
            const float sig = __frcp_rn(1.0f + expf(-gv));
            out_row[d] = __float2bfloat16_rn((xv * inv) * wv * sig);
        }
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename WT, bool PH>
void launch_strided_gated_rmsnorm(
    bool can_fast_d128,
    bool can_vec8,
    const __nv_bfloat16* op,
    const __nv_bfloat16* zp,
    const WT* wp,
    __nv_bfloat16* outp,
    int64_t total_rows,
    int64_t H,
    int64_t D,
    int64_t stride_z_t,
    float eps,
    cudaStream_t stream
) {
    if (can_fast_d128) {
        const int64_t blocks = (total_rows + kFastRowsPerCta - 1) / kFastRowsPerCta;
        strided_gated_rmsnorm_d128_kernel<WT, PH>
            <<<static_cast<unsigned int>(blocks), kFastThreads, 0, stream>>>(
                op, zp, wp, outp, total_rows, H, stride_z_t, eps);
    } else {
        const int64_t blocks = (total_rows + kGenRowsPerCta - 1) / kGenRowsPerCta;
        strided_gated_rmsnorm_generic_kernel<WT, PH>
            <<<static_cast<unsigned int>(blocks), kGenThreads, 0, stream>>>(
                op, zp, wp, outp, total_rows, H, D, stride_z_t, eps, can_vec8);
    }
}

void strided_gated_rmsnorm_forward(
    torch::Tensor o,
    torch::Tensor z,
    torch::Tensor weight,
    torch::Tensor out,
    double eps
) {
    TORCH_CHECK(o.is_cuda() && z.is_cuda() && weight.is_cuda() && out.is_cuda(),
                "strided_gated_rmsnorm_cuda requires CUDA tensors");
    TORCH_CHECK(o.dim() == 3 && z.sizes() == o.sizes() && out.sizes() == o.sizes(),
                "o, z, out must be 3D [T, H, D] tensors with identical shapes");
    TORCH_CHECK(o.scalar_type() == at::ScalarType::BFloat16 &&
                z.scalar_type() == at::ScalarType::BFloat16 &&
                out.scalar_type() == at::ScalarType::BFloat16,
                "o, z, out must be BFloat16");
    TORCH_CHECK(o.is_contiguous() && out.is_contiguous(),
                "o and out must be contiguous");
    const int64_t T = o.size(0);
    const int64_t H = o.size(1);
    const int64_t D = o.size(2);
    TORCH_CHECK(z.stride(1) == D && z.stride(2) == 1,
                "z must have stride(-2) == D and stride(-1) == 1");
    const bool per_head = (weight.dim() == 2);
    if (per_head) {
        TORCH_CHECK(weight.size(0) == H && weight.size(1) == D && weight.is_contiguous(),
                    "2D weight must be contiguous [H, D]");
    } else {
        TORCH_CHECK(weight.dim() == 1 && weight.size(0) == D && weight.is_contiguous(),
                    "1D weight must be contiguous [D]");
    }
    TORCH_CHECK(weight.scalar_type() == at::ScalarType::Float ||
                weight.scalar_type() == at::ScalarType::BFloat16,
                "weight must be Float32 or BFloat16");

    const int64_t total_rows = T * H;
    if (total_rows == 0 || D == 0) {
        return;
    }

    const int64_t stride_z_t = z.stride(0);
    const auto* op = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>());
    const auto* zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>());
    auto* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    const bool can_vec8 =
        (D % 8 == 0) &&
        (stride_z_t % 8 == 0) &&
        is_aligned_16(op) &&
        is_aligned_16(zp) &&
        is_aligned_16(outp);
    const bool can_fast_d128 =
        can_vec8 &&
        (D == 128) &&
        is_aligned_16(weight.data_ptr());

    const c10::cuda::CUDAGuard device_guard(o.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float eps_f = static_cast<float>(eps);
    if (weight.scalar_type() == at::ScalarType::Float) {
        const float* wp = weight.data_ptr<float>();
        if (per_head) {
            launch_strided_gated_rmsnorm<float, true>(
                can_fast_d128, can_vec8, op, zp, wp, outp, total_rows, H, D, stride_z_t, eps_f, stream);
        } else {
            launch_strided_gated_rmsnorm<float, false>(
                can_fast_d128, can_vec8, op, zp, wp, outp, total_rows, H, D, stride_z_t, eps_f, stream);
        }
    } else {
        const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
        if (per_head) {
            launch_strided_gated_rmsnorm<__nv_bfloat16, true>(
                can_fast_d128, can_vec8, op, zp, wp, outp, total_rows, H, D, stride_z_t, eps_f, stream);
        } else {
            launch_strided_gated_rmsnorm<__nv_bfloat16, false>(
                can_fast_d128, can_vec8, op, zp, wp, outp, total_rows, H, D, stride_z_t, eps_f, stream);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "strided_gated_rmsnorm_forward",
        &strided_gated_rmsnorm_forward,
        "Vectorized CUDA strided gated RMSNorm (BF16 rows, FP32/BF16 gain)");
}
