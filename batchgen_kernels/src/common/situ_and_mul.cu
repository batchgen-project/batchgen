// Copyright (c) 2025-2026 BatchGen Team
// Licensed under the Apache License, Version 2.0
//
// Vectorized CUDA C++ SiTU-and-multiply activation:
//   gate = x[..., :d], up = x[..., d:]
//   situ_a = beta * tanh(gate / beta) * sigmoid(gate)
//   if has_linear_beta: up = linear_beta * tanh(up / linear_beta)
//   out = situ_a * up
//
// Fast path: 128-bit (uint4, 8 BF16 elements/thread) coalesced loads/stores
// on BF16 -> BF16 with 2D grid (rows, cdiv(d / 8, 256)) — zero integer division,
// zero shared memory, supports strided 2D row slices (stride(1) == 1).
// Generic path: supports any (BF16/FP16/FP32) -> (BF16/FP16/FP32) combination
// and arbitrary unaligned / tail widths.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace {

constexpr int kThreads = 256;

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

__device__ __forceinline__ float fast_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

template <bool HAS_LINEAR_BETA>
__device__ __forceinline__ float eval_situ_mul(
    float gate,
    float up,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
    const float sig = __frcp_rn(1.0f + __expf(-gate));
    const float situ_a = beta * fast_tanh_f32(gate * inv_beta) * sig;
    if constexpr (HAS_LINEAR_BETA) {
        up = linear_beta * fast_tanh_f32(up * inv_linear_beta);
    }
    return situ_a * up;
}

template <bool HAS_LINEAR_BETA>
__global__ void __launch_bounds__(kThreads, 4) situ_and_mul_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int64_t d,
    int64_t vec_d,
    int64_t stride_x,
    int64_t stride_y,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t col_vec = static_cast<int64_t>(blockIdx.y) * kThreads + threadIdx.x;
    if (col_vec >= vec_d) {
        return;
    }

    const __nv_bfloat16* x_row = x_ptr + row * stride_x;
    const uint4 g_u4 = __ldcs(reinterpret_cast<const uint4*>(x_row) + col_vec);
    const uint4 u_u4 = __ldcs(reinterpret_cast<const uint4*>(x_row + d) + col_vec);

    float g[8], u[8], out[8];
    unpack_u4_bf16(g_u4, g);
    unpack_u4_bf16(u_u4, u);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = eval_situ_mul<HAS_LINEAR_BETA>(
            g[i], u[i], beta, inv_beta, linear_beta, inv_linear_beta);
    }

    __stcs(reinterpret_cast<uint4*>(y_ptr + row * stride_y) + col_vec, pack_f32_to_u4_bf16(out));
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <typename InT, typename OutT, bool HAS_LINEAR_BETA>
__global__ void __launch_bounds__(kThreads, 4) situ_and_mul_generic_kernel(
    const InT* __restrict__ x_ptr,
    OutT* __restrict__ y_ptr,
    int64_t d,
    int64_t stride_x,
    int64_t stride_y,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t col = static_cast<int64_t>(blockIdx.y) * kThreads + threadIdx.x;
    if (col >= d) {
        return;
    }
    const InT* x_row = x_ptr + row * stride_x;
    const float g = to_f32<InT>(x_row[col]);
    const float u = to_f32<InT>(x_row[d + col]);
    const float res = eval_situ_mul<HAS_LINEAR_BETA>(
        g, u, beta, inv_beta, linear_beta, inv_linear_beta);
    y_ptr[row * stride_y + col] = from_f32<OutT>(res);
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename InT, typename OutT>
void launch_generic(
    const void* x_ptr,
    void* y_ptr,
    int64_t rows,
    int64_t d,
    int64_t stride_x,
    int64_t stride_y,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_linear_beta,
    cudaStream_t stream
) {
    const dim3 grid(
        static_cast<unsigned int>(rows),
        static_cast<unsigned int>((d + kThreads - 1) / kThreads));
    if (has_linear_beta) {
        situ_and_mul_generic_kernel<InT, OutT, true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const InT*>(x_ptr),
            reinterpret_cast<OutT*>(y_ptr),
            d, stride_x, stride_y, beta, inv_beta, linear_beta, inv_linear_beta);
    } else {
        situ_and_mul_generic_kernel<InT, OutT, false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const InT*>(x_ptr),
            reinterpret_cast<OutT*>(y_ptr),
            d, stride_x, stride_y, beta, inv_beta, linear_beta, inv_linear_beta);
    }
}

template <typename InT>
void dispatch_situ_out(
    at::ScalarType out_type,
    const void* x_ptr,
    void* y_ptr,
    int64_t rows,
    int64_t d,
    int64_t stride_x,
    int64_t stride_y,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_linear_beta,
    cudaStream_t stream
) {
    switch (out_type) {
        case at::ScalarType::BFloat16:
            launch_generic<InT, __nv_bfloat16>(
                x_ptr, y_ptr, rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        case at::ScalarType::Half:
            launch_generic<InT, __half>(
                x_ptr, y_ptr, rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        case at::ScalarType::Float:
            launch_generic<InT, float>(
                x_ptr, y_ptr, rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        default:
            TORCH_CHECK(false, "situ_and_mul_cuda unsupported output dtype: ", out_type);
    }
}

void situ_and_mul_forward(
    torch::Tensor x,
    torch::Tensor y,
    double beta_d,
    bool has_linear_beta,
    double linear_beta_d
) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "situ_and_mul_cuda requires CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "x and y must be 2D");
    TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1,
                "x and y must have inner stride 1");
    const int64_t rows = x.size(0);
    const int64_t d = y.size(1);
    TORCH_CHECK(x.size(1) == 2 * d && y.size(0) == rows,
                "x must be [rows, 2*d] and y must be [rows, d]");
    if (rows == 0 || d == 0) {
        return;
    }

    const float beta = static_cast<float>(beta_d);
    const float inv_beta = 1.0f / beta;
    const float linear_beta = has_linear_beta ? static_cast<float>(linear_beta_d) : 1.0f;
    const float inv_linear_beta = 1.0f / linear_beta;

    const int64_t stride_x = x.stride(0);
    const int64_t stride_y = y.stride(0);

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (x.scalar_type() == at::ScalarType::BFloat16 &&
        y.scalar_type() == at::ScalarType::BFloat16 &&
        (d % 8 == 0) &&
        (stride_x % 8 == 0) &&
        (stride_y % 8 == 0) &&
        is_aligned_16(x.data_ptr()) &&
        is_aligned_16(y.data_ptr())) {
        const int64_t vec_d = d / 8;
        const dim3 grid(
            static_cast<unsigned int>(rows),
            static_cast<unsigned int>((vec_d + kThreads - 1) / kThreads));
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
        if (has_linear_beta) {
            situ_and_mul_bf16_vec8_kernel<true><<<grid, kThreads, 0, stream>>>(
                xp, yp, d, vec_d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta);
        } else {
            situ_and_mul_bf16_vec8_kernel<false><<<grid, kThreads, 0, stream>>>(
                xp, yp, d, vec_d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    switch (x.scalar_type()) {
        case at::ScalarType::BFloat16:
            dispatch_situ_out<__nv_bfloat16>(
                y.scalar_type(), x.data_ptr(), y.data_ptr(), rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        case at::ScalarType::Half:
            dispatch_situ_out<__half>(
                y.scalar_type(), x.data_ptr(), y.data_ptr(), rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        case at::ScalarType::Float:
            dispatch_situ_out<float>(
                y.scalar_type(), x.data_ptr(), y.data_ptr(), rows, d, stride_x, stride_y,
                beta, inv_beta, linear_beta, inv_linear_beta, has_linear_beta, stream);
            break;
        default:
            TORCH_CHECK(false, "situ_and_mul_cuda unsupported input dtype: ", x.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "situ_and_mul_forward",
        &situ_and_mul_forward,
        "Vectorized CUDA SiTU-and-multiply forward (BF16/FP16/FP32)");
}
