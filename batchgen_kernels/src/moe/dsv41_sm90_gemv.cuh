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

__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t em = mag == 0 ? 0u : mag == 1 ? 0x3f000000u :
        (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22);
    return __uint_as_float(((nib & 8u) << 28) | em);
}

// This translation unit uses --use_fast_math. Keep subnormal scales (byte
// zero) through the FP32 operations by omitting .ftz on these portable ops.
__device__ __forceinline__ float scaled_add(float acc, float dot, float sa, float sw) {
    float scale, result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(scale) : "f"(sa), "f"(sw));
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(dot), "f"(scale), "f"(acc));
    return result;
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_down_sync(0xffffffffu, x, d);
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

template<int TILE_M>
__global__ void dsv41_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ a_s,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_s,
    nv_bfloat16* __restrict__ out, int M, int N, int K) {
    const int n = blockIdx.x * 4 + threadIdx.x / 32;
    if (n >= N) return;
    const int lane = threadIdx.x % 32, groups = K / 32;
    for (int64_t m0 = blockIdx.y * TILE_M; m0 < M; m0 += gridDim.y * TILE_M) {
        float acc[TILE_M] = {};
        for (int g = lane; g < groups; g += 32) {
            FP8Group b(w + int64_t(n) * K + g * 32);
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
                    float2 x = a.pair(j), y = b.pair(j);
                    dot += x.x * y.x;
                    dot += x.y * y.y;
                }
                acc[i] = scaled_add(acc[i], dot, sa, sw);
            }
        }
        #pragma unroll
        for (int i = 0; i < TILE_M; ++i) {
            float sum = warp_sum(acc[i]);
            if (!lane && m0 + i < M) out[(m0 + i) * N + n] = __float2bfloat16(sum);
        }
    }
}

template<bool FUSED, int TILE_M>
__device__ __forceinline__ void expert_tile(
    const uint8_t* a_q, const uint8_t* a_s, const uint8_t* w, const uint8_t* w_s,
    const float* routes, nv_bfloat16* out, int64_t wn, int n, int width,
    int groups, int64_t start, int rows) {
    const int lane = threadIdx.x % 32;
    float gate[TILE_M] = {}, up[TILE_M] = {};
    for (int g = lane; g < groups; g += 32) {
        const auto weights = reinterpret_cast<const uint4*>(w);
        int64_t wi = wn * groups + g;
        uint4 wg = __ldg(weights + wi), wu{};
        float sg = decode_ue8m0_f32(__ldg(w_s + wi)), su = 0;
        if constexpr (FUSED) {
            wi += int64_t(width) * groups;
            wu = __ldg(weights + wi);
            su = decode_ue8m0_f32(__ldg(w_s + wi));
        }
        #pragma unroll
        for (int i = 0; i < TILE_M; ++i) {
            if (i >= rows) continue;
            int64_t ix = (start + i) * groups + g;
            FP8Group a(a_q + ix * 32);
            float sa = decode_ue8m0_f32(__ldg(a_s + ix));
            float dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 x = a.pair(j);
                unsigned b = word(wg, j / 4) >> (8 * (j % 4));
                dg += x.x * e2m1(b);
                dg += x.y * e2m1(b >> 4);
                if constexpr (FUSED) {
                    unsigned u = word(wu, j / 4) >> (8 * (j % 4));
                    du += x.x * e2m1(u);
                    du += x.y * e2m1(u >> 4);
                }
            }
            gate[i] = scaled_add(gate[i], dg, sa, sg);
            if constexpr (FUSED) up[i] = scaled_add(up[i], du, sa, su);
        }
    }
    #pragma unroll
    for (int i = 0; i < TILE_M; ++i) {
        if (i >= rows) continue;
        float v = warp_sum(gate[i]);
        if constexpr (FUSED) {
            float u = warp_sum(up[i]);
            if (!lane) {
                v = fminf(__bfloat162float(__float2bfloat16(v)), 10.f);
                u = fmaxf(-10.f, fminf(__bfloat162float(__float2bfloat16(u)), 10.f));
                v = v * (1.f / (1.f + __expf(-v))) * u * routes[start + i];
            }
        }
        if (!lane) out[(start + i) * width + n] = __float2bfloat16(v);
    }
}

template<bool FUSED_SWIGLU>
__global__ void dsv41_mxfp4_ep8_gemv_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ a_s,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_s,
    const int* starts, const int* counts, const int* active, const int* active_count,
    const float* routes, nv_bfloat16* out, int cap, int experts, int N, int K) {
    const int width = FUSED_SWIGLU ? N / 2 : N;
    const int64_t total = int64_t(min(*active_count, experts)) * width;
    for (int64_t idx = int64_t(blockIdx.x) * 4 + threadIdx.x / 32; idx < total;
         idx += int64_t(gridDim.x) * 4) {
        int e = active[idx / width], n = idx % width;
        if (unsigned(e) >= unsigned(experts)) continue;
        int start = starts[e], em = counts[e];
        if (start < 0 || em > cap - start) continue;
        int64_t wn = int64_t(e) * N + n;
        for (int m = 0; m < em;) {
            int rows = min(4, em - m);
            if (rows == 1)
                expert_tile<FUSED_SWIGLU, 1>(a_q, a_s, w, w_s, routes, out, wn, n,
                                           width, K / 32, start + m, 1);
            else
                expert_tile<FUSED_SWIGLU, 4>(a_q, a_s, w, w_s, routes, out, wn, n,
                                           width, K / 32, start + m, rows);
            m += rows;
        }
    }
}

__device__ __forceinline__ void quant_group(
    const nv_bfloat16* x, uint8_t* q, uint8_t* scales, int64_t src, int64_t dst) {
    int lane = threadIdx.x % 32;
    float v = __bfloat162float(x[src * 32 + lane]);
    float amax = isfinite(v) ? fmaxf(fabsf(v), 1e-4f) : INFINITY;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float s = fmaxf(__fdiv_rn(amax, 448.f), 0x1p-24f);
    if (!(s <= __uint_as_float(0x7f000000u))) __trap();
    uint8_t e = ((__float_as_uint(s) + 0x007fffffu) & 0x7f800000u) >> 23;
    float scale = __uint_as_float(uint32_t(e) << 23);
    q[dst * 32 + lane] = __nv_cvt_float_to_fp8(
        fminf(fmaxf(v / scale, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
    if (!lane) scales[dst] = e;
}

__global__ void dsv41_sm90_gather_quant_fp8_kernel(
    const nv_bfloat16* __restrict__ x, const int64_t* __restrict__ slots,
    const float* __restrict__ routes, const int* __restrict__ total_live,
    uint8_t* __restrict__ a_q, uint8_t* __restrict__ a_s,
    float* __restrict__ grouped_routes, int K, int top_k) {
    const int slot = blockIdx.x, groups = K / 32;
    int64_t row = slots[slot];
    if (row < 0 || row >= *total_live || row >= gridDim.x) return;
    int g = blockIdx.y * 8 + threadIdx.x / 32;
    if (g < groups)
        quant_group(x, a_q, a_s, int64_t(slot / top_k) * groups + g, row * groups + g);
    if (!blockIdx.y && !threadIdx.x) grouped_routes[row] = routes[slot];
}

__global__ void dsv41_sm90_quant_fp8_live_kernel(
    const nv_bfloat16* __restrict__ x, const int* __restrict__ total_live,
    uint8_t* __restrict__ a_q, uint8_t* __restrict__ a_s, int cap, int K) {
    int row = blockIdx.x, groups = K / 32;
    if (row >= cap || row >= *total_live) return;
    int g = blockIdx.y * 8 + threadIdx.x / 32;
    int64_t ix = int64_t(row) * groups + g;
    if (g < groups) quant_group(x, a_q, a_s, ix, ix);
}

}  // namespace dsv41
