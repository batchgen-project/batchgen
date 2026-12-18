#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace dsv41 {

__device__ __forceinline__ float decode_ue8m0_f32(uint8_t e) {
    return __uint_as_float(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : uint32_t(e) << 23);
}

__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t raw) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    __half2 h;
    memcpy(&h, &hr, sizeof(h));
    return __half22float2(h);
}

// This translation unit uses --use_fast_math. Keep subnormal scales (byte
// zero) through the FP32 operations by omitting .ftz on these portable ops.
__device__ __forceinline__ float scaled_add(float acc, float dot, float sa, float sw) {
    float scale, result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(scale) : "f"(sa), "f"(sw));
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(dot), "f"(scale), "f"(acc));
    return result;
}

template<int WIDTH>
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = WIDTH / 2; d; d >>= 1) {
        float y = __shfl_down_sync(0xffffffffu, x, d, WIDTH);
        asm("add.rn.f32 %0, %1, %2;" : "=f"(x) : "f"(x), "f"(y));
    }
    return x;
}

// All word indices are compile-time constants after unrolling.
__device__ __forceinline__ uint32_t word(uint4 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

struct FP8Group {
    uint4 lo, hi;
    __device__ __forceinline__ explicit FP8Group(const uint8_t* p) {
        auto v = reinterpret_cast<const uint4*>(p);
        lo = __ldg(v);
        hi = __ldg(v + 1);
    }
    __device__ __forceinline__ float2 pair(int i) const {
        return fp8x2_to_f2(word(i < 8 ? lo : hi, (i >> 1) & 3) >> (16 * (i & 1)));
    }
};

template<int TILE_M, int WIDTH>
__global__ void dsv41_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ a_s,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_s,
    nv_bfloat16* __restrict__ out, int M, int N, int K) {
    const int n = blockIdx.x * (128 / WIDTH) + threadIdx.x / WIDTH;
    if (n >= N) return;
    const int lane = threadIdx.x % WIDTH, groups = K / 32;
    for (int64_t m0 = blockIdx.y * TILE_M; m0 < M; m0 += gridDim.y * TILE_M) {
        float acc[TILE_M] = {};
        for (int g = lane; g < groups; g += WIDTH) {
            FP8Group b(w + int64_t(n) * K + g * 32);
            float2 decoded[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) decoded[j] = b.pair(j);
            float sw = decode_ue8m0_f32(__ldg(w_s + int64_t(n / 32) * groups + g));
            #pragma unroll
            for (int i = 0; i < TILE_M; ++i) {
                if (m0 + i >= M) continue;
                int64_t ix = (m0 + i) * groups + g;
                FP8Group a(a_q + ix * 32);
                float sa = decode_ue8m0_f32(__ldg(a_s + ix));
                float dot = 0;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 x = a.pair(j), y = decoded[j];
                    dot += x.x * y.x;
                    dot += x.y * y.y;
                }
                acc[i] = scaled_add(acc[i], dot, sa, sw);
            }
        }
        #pragma unroll
        for (int i = 0; i < TILE_M; ++i) {
            float sum = warp_sum<WIDTH>(acc[i]);
            if (!lane && m0 + i < M) out[(m0 + i) * N + n] = __float2bfloat16(sum);
        }
    }
}

struct ActivationTile {
    // E4M3 values are exactly representable in half. XOR the column
    // for conflict-free quartet stores and consecutive lane reads.
    __half2 pairs[16][32];
    float scale[32];
};

template<bool SWIGLU>
__device__ __forceinline__ void quantize_group(
        ActivationTile& tile, const nv_bfloat16* src, int K, float limit) {
    const int group = threadIdx.x / 4, part = threadIdx.x % 4;
    uint4 gate = __ldg(reinterpret_cast<const uint4*>(src) + part);
    uint4 up = {};
    if constexpr (SWIGLU) up = __ldg(reinterpret_cast<const uint4*>(src + K) + part);
    float v[8];
    float peak = 1.e-4f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int shift = (j & 1) * 16;
        float a = __uint_as_float((word(gate, j / 2) >> shift) << 16);
        if constexpr (SWIGLU) {
            float b = __uint_as_float((word(up, j / 2) >> shift) << 16);
            a = fminf(a, limit);
            float act = a * (1.f / (1.f + exp2f(-a * 1.4426950408889634f)))
                        * fminf(limit, fmaxf(-limit, b));
            a = __bfloat162float(__float2bfloat16_rn(act));
        }
        if ((__float_as_uint(a) & 0x7fffffffU) >= 0x7f800000U) asm volatile("trap;");
        v[j] = a;
        peak = fmaxf(peak, fabsf(a));
    }
    // Only complete quartets enter, including in the K tail.
    unsigned mask = 0xfu << (threadIdx.x & 28);
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
    unsigned bits = (__float_as_uint(__fdiv_rn(peak, 448.f)) + 0x7fffffu) & 0x7f800000u;
    if (!part) tile.scale[group] = __uint_as_float(bits);
    float inv = __uint_as_float(0x7f000000u - bits);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = make_float2(v[j * 2] * inv, v[j * 2 + 1] * inv);
        auto q = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3);
        tile.pairs[part * 4 + j][group ^ (part * 8)] = __half2(h);
    }
}


// Single-barrier M=1 fast path for K <= 5120 (groups <= 160): quantizes all groups
// once into bank-conflict-free shared memory (stride 17), then streams weights barrier-free.
template<bool SWIGLU>
__global__ void dsv41_sm90_mxfp8_m1_kernel(
        const nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
        const uint8_t* __restrict__ ws, nv_bfloat16* __restrict__ out,
        int N, int K, float limit) {
    __shared__ __half2 sh_pairs[160][17];
    __shared__ float sh_scale[160];
    __shared__ float sh_ws[160];
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int groups = K >> 5;
    const uint8_t* ws_row = ws + int64_t(n >> 5) * groups;
    for (int g = threadIdx.x; g < groups; g += 128)
        sh_ws[g] = decode_ue8m0_f32(__ldg(ws_row + g));
    const int part = threadIdx.x & 3;
    const unsigned qmask = 0xfu << (threadIdx.x & 28);
    for (int g = threadIdx.x >> 2; g < groups; g += 32) {
        const nv_bfloat16* src = x + int64_t(g) * 32;
        uint4 gate = __ldg(reinterpret_cast<const uint4*>(src) + part);
        uint4 up = {};
        if constexpr (SWIGLU) up = __ldg(reinterpret_cast<const uint4*>(src + K) + part);
        float v[8];
        float peak = 1.e-4f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int shift = (j & 1) * 16;
            float a = __uint_as_float((word(gate, j / 2) >> shift) << 16);
            if constexpr (SWIGLU) {
                float b = __uint_as_float((word(up, j / 2) >> shift) << 16);
                a = fminf(a, limit);
                float act = a * (1.f / (1.f + exp2f(-a * 1.4426950408889634f)))
                            * fminf(limit, fmaxf(-limit, b));
                a = __bfloat162float(__float2bfloat16_rn(act));
            }
            if ((__float_as_uint(a) & 0x7fffffffU) >= 0x7f800000U) asm volatile("trap;");
            v[j] = a;
            peak = fmaxf(peak, fabsf(a));
        }
        peak = fmaxf(peak, __shfl_xor_sync(qmask, peak, 1, 4));
        peak = fmaxf(peak, __shfl_xor_sync(qmask, peak, 2, 4));
        unsigned bits = (__float_as_uint(__fdiv_rn(peak, 448.f)) + 0x7fffffu) & 0x7f800000u;
        if (!part) sh_scale[g] = __uint_as_float(bits);
        float inv = __uint_as_float(0x7f000000u - bits);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = make_float2(v[j * 2] * inv, v[j * 2 + 1] * inv);
            auto q = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
            __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3);
            sh_pairs[g][part * 4 + j] = __half2(h);
        }
    }
    __syncthreads();
    const uint8_t* w_row = w + int64_t(n) * K;
    float acc = 0.f;
    for (int g = lane; g < groups; g += 32) {
        FP8Group b(w_row + int64_t(g) * 32);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float2 a = __half22float2(sh_pairs[g][j]);
            float2 y = b.pair(j);
            dot += a.x * y.x;
            dot += a.y * y.y;
        }
        acc = scaled_add(acc, dot, sh_scale[g], sh_ws[g]);
    }
    float sum = warp_sum<32>(acc);
    if (!lane) out[n] = __float2bfloat16(sum);
}

template<int ROWS, int WIDTH, bool SWIGLU>
__global__ void dsv41_sm90_mxfp8_smallm_kernel(
        const nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
        const uint8_t* __restrict__ ws, nv_bfloat16* __restrict__ out,
        int M, int N, int K, float limit) {
    __shared__ ActivationTile tile[ROWS];
    __shared__ float weight_scale[32];
    constexpr int cols = 128 / WIDTH;
    const int n = blockIdx.x * cols + threadIdx.x / WIDTH;
    const int m0 = blockIdx.y * ROWS;
    const int lane = threadIdx.x % WIDTH, groups = K / 32;
    float acc[ROWS] = {};
    for (int base = 0; base < groups; base += WIDTH) {
        if (base) __syncthreads();
        // All columns in the CTA belong to one 32-row scale block.
        if (threadIdx.x < WIDTH && base + threadIdx.x < groups)
            weight_scale[threadIdx.x] = decode_ue8m0_f32(
                __ldg(ws + int64_t(n / 32) * groups + base + threadIdx.x));
        int g = base + threadIdx.x / 4;
        if (g < groups && g < base + WIDTH) {
            #pragma unroll 1
            for (int i = 0; i < ROWS && m0 + i < M; ++i) {
                auto src = x + int64_t(m0 + i) * K * (SWIGLU ? 2 : 1) + g * 32;
                quantize_group<SWIGLU>(tile[i], src, K, limit);
            }
        }
        __syncthreads();
        if (base + lane >= groups) continue;
        FP8Group b(w + int64_t(n) * K + (base + lane) * 32);
        float2 decoded[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) decoded[j] = b.pair(j);
        float sw = weight_scale[lane];
        #pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (m0 + i >= M) continue;
            float dot = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 a = __half22float2(tile[i].pairs[j][lane ^ ((j / 4) * 8)]);
                dot += a.x * decoded[j].x;
                dot += a.y * decoded[j].y;
            }
            acc[i] = scaled_add(acc[i], dot, tile[i].scale[lane], sw);
        }
    }
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        float sum = warp_sum<WIDTH>(acc[i]);
        if (!lane && m0 + i < M) out[int64_t(m0 + i) * N + n] = __float2bfloat16(sum);
    }
}


}  // namespace dsv41

// The original pybind GEMV accepts only prequantized operands. Register
// the BF16 overload in the same extension without changing that ABI.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <optional>

namespace dsv41 {

// Validators defined by the including Marlin translation unit.
static void check_matrix(const at::Tensor&);
static void check_tensor(const at::Tensor&, const at::Tensor&, at::ScalarType,
                         at::IntArrayRef, const char*);
static const uint8_t* payload(const at::Tensor&, const at::Tensor&, at::IntArrayRef);
static const uint8_t* scales(const at::Tensor&, const at::Tensor&, at::IntArrayRef);

static void smallm_out(const at::Tensor& x, const at::Tensor& w, const at::Tensor& ws,
                       at::Tensor out, std::optional<double> limit) {
    check_matrix(x);
    check_matrix(w);
    const int m = x.size(0), n = w.size(0), k = w.size(1);
    TORCH_CHECK(m > 0 && m <= 16 && n > 0 && n % 32 == 0, "invalid small-M GEMV shape");
    check_tensor(x, x, at::kBFloat16, {m, int64_t(k) * (limit ? 2 : 1)}, "activation");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "GEMV activation must be 16-byte aligned");
    auto b = payload(w, x, {n, k});
    auto sb = scales(ws, x, {n / 32, k / 32});
    check_tensor(out, x, at::kBFloat16, {m, n}, "output");
    const auto dst = reinterpret_cast<uintptr_t>(out.data_ptr());
    for (const auto* input : {&x, &w, &ws}) {
        const auto src = reinterpret_cast<uintptr_t>(input->data_ptr());
        TORCH_CHECK(dst + out.nbytes() <= src || src + input->nbytes() <= dst,
                    "GEMV output overlaps an input");
    }
    const c10::cuda::CUDAGuard guard(x.device());
    auto run = [&](auto rows, auto width, auto fused) {
        constexpr int R = decltype(rows)::value, W = decltype(width)::value;
        dim3 grid(n / (128 / W), (m + R - 1) / R);
        dsv41_sm90_mxfp8_smallm_kernel<R, W, decltype(fused)::value>
            <<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
                static_cast<const nv_bfloat16*>(x.data_ptr()), b, sb,
                static_cast<nv_bfloat16*>(out.data_ptr()), m, n, k, float(limit.value_or(0)));
    };
    auto launch = [&](auto rows, auto fused) {
        if (k <= 512 && n >= 132 * 8) run(rows, std::integral_constant<int, 16>{}, fused);
        else run(rows, std::integral_constant<int, 32>{}, fused);
    };
    auto dispatch = [&](auto fused) {
        if (m == 1 && k <= 5120 && !(k <= 512 && n >= 132 * 8)) {
            dsv41_sm90_mxfp8_m1_kernel<decltype(fused)::value>
                <<<n / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
                    static_cast<const nv_bfloat16*>(x.data_ptr()), b, sb,
                    static_cast<nv_bfloat16*>(out.data_ptr()), n, k, float(limit.value_or(0)));
        } else if (m == 1) launch(std::integral_constant<int, 1>{}, fused);
        else if (m == 2) launch(std::integral_constant<int, 2>{}, fused);
        else if (m <= 4) launch(std::integral_constant<int, 4>{}, fused);
        else launch(std::integral_constant<int, 8>{}, fused);
    };
    if (limit) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(batchgen, lib) {
    lib.def("dsv41_sm90_mxfp8_smallm(Tensor x, Tensor w, Tensor ws, Tensor(a!) out, float? limit) -> ()");
}
TORCH_LIBRARY_IMPL(batchgen, CUDA, lib) {
    lib.impl("dsv41_sm90_mxfp8_smallm", TORCH_FN(smallm_out));
}

}  // namespace dsv41
