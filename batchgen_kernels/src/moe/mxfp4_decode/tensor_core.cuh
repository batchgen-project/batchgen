// SM100-family single-CTA block-scaled MMA. Addresses in UMMA descriptors
// are in units of 16 bytes. Each instruction consumes one K=32 scale byte.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace mxfp4_decode {

__device__ inline unsigned shared_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ inline void init_barrier(uint64_t* bar, int arrivals) {
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_addr(bar)),
        "r"(arrivals)
        : "memory");
}

__device__ inline void wait_barrier(uint64_t* bar, int phase) {
    asm volatile(
        "{ .reg .pred ready;\n"
        "W: mbarrier.try_wait.parity.shared.b64 ready, [%0], %1;\n"
        "@!ready bra W; }" ::"r"(shared_addr(bar)),
        "r"(phase)
        : "memory");
}

__device__ inline float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ inline uint64_t descriptor(const void* p, bool swizzle) {
    const uint64_t stride = swizzle ? 1024 : 128;
    return (uint64_t(shared_addr(p)) >> 4) | ((stride >> 4) << 32) |
           (1ull << 46) | (swizzle ? (2ull << 61) : 0);
}

__device__ inline void copy_scales(unsigned tmem, const void* scales) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem),
                 "l"(descriptor(scales, false))
                 : "memory");
}

template <int N>
__device__ inline void mma_stage(unsigned accum, unsigned scales, const void* a,
                                 const void* b, bool first) {
    // M=128 weight rows (E2M1), N token columns (E4M3), UE8M0 scales.
    constexpr unsigned format =
        (1u << 27) | (1u << 23) | ((N / 8) << 17) | (5u << 7);
    const uint64_t ad = descriptor(a, true), bd = descriptor(b, true);
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        unsigned instr = format | (k << 29) | (k << 4);
        asm volatile(
            "{ .reg .pred add; setp.ne.u32 add, %6, 0;\n"
            "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
            "[%0], %1, %2, %3, [%4], [%5], add; }" ::"r"(accum),
            "l"(ad + 2 * k), "l"(bd + 2 * k), "r"(instr), "r"(scales),
            "r"(scales + 4), "r"(int(!first || k))
            : "memory");
    }
}

__device__ inline bool elect_one_lane() {
    unsigned leader;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }"
                 : "=r"(leader));
    return leader != 0;
}

// Each lane reads one TMEM row, with consecutive columns in successive registers.
template <int N>
__device__ __forceinline__ void load_accumulator_n(unsigned tmem, float (&d)[N]) {
    static_assert(N == 8 || N == 16 || N == 32);
    if constexpr (N == 8) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
                       "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                     : "r"(tmem) : "memory");
    } else if constexpr (N == 16) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,"
                     "%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
                       "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
                       "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]),
                       "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
                     : "r"(tmem) : "memory");
    } else {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,"
                     "%8,%9,%10,%11,%12,%13,%14,%15,"
                     "%16,%17,%18,%19,%20,%21,%22,%23,"
                     "%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
                       "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
                       "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]),
                       "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
                       "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
                       "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
                       "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
                       "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                     : "r"(tmem) : "memory");
    }
}

}  // namespace mxfp4_decode
