#pragma once
#include <cstdint>
#include <cuda_fp8.h>

// The routing extension uses --use_fast_math. Make its flush-to-zero
// multiplications explicit so the native decode extension emits the same bytes.
__device__ __forceinline__ float mxfp8_mul_ftz(float x, float y) {
    float product;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(product) : "f"(x), "f"(y));
    return product;
}

__device__ __forceinline__ uint8_t gst_compute_ue8m0_from_amax(float amax) {
    float s = mxfp8_mul_ftz(amax, 1.0f / 448.0f);
    if (s <= 0.0f) return 0u;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1000)
    uint16_t res;
    asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(res) : "f"(s), "f"(s));
    return static_cast<uint8_t>(res & 0xffu);
#else
    uint32_t bits = __float_as_uint(s);
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    if (exp == 0u) {
        return (mant > 0x400000u) ? 1u : 0u;
    }
    if (exp >= 254u) {
        return 254u;
    }
    if (mant != 0u) {
        exp += 1u;
    }
    return static_cast<uint8_t>(exp);
#endif
}

__device__ __forceinline__ float mxfp8_inv_scale(uint8_t scale) {
    if (scale == 0) return 0.f;
    if (scale >= 254) return 1.f / __uint_as_float(unsigned(scale) << 23);
    return __uint_as_float((254u - scale) << 23);
}
