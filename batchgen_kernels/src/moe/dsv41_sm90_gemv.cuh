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

}  // namespace dsv41
