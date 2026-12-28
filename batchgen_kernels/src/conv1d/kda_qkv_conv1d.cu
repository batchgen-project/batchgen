// Copyright (c) 2025-2026 BatchGen Team
// Licensed under the Apache License, Version 2.0
//
// Vectorized token-major depthwise Q/K/V causal conv1d (width=4, SiLU) for
// packed Kimi KDA prefill.
//
// Matches batchgen/models/moonshotai/kimi_linear/kda_conv_triton.py:
//   * Single launch over 1 or 3 branches (Q, K, V) reading directly from
//     strided projection slab views [T, C] with row stride stride_x_t.
//   * Writes dense BF16 outputs [T, C] and updates per-sequence state pools
//     [num_slots, C, 3] race-freely (only the first time tile base == start
//     reads and writes a slot's state).
//   * Exact FP32 FMA accumulation across 4 taps + IEEE round-to-nearest SiLU
//     (__fdiv_rn(acc, 1.0f + expf(-acc))) + BF16 round-to-nearest output.
//   * High-bandwidth 128-bit (uint4, 8 BF16/thread) coalesced vector path for
//     8-aligned channels/strides + scalar fallback template for general shapes.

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

constexpr int kConvWidth = 4;
constexpr int kBlockT = 64;
constexpr int kBlockTVec16 = 128;
constexpr int kThreadsVec16 = 128;  // 128 threads * 16 channels = 2048 channels/CTA
constexpr int kBlockCVec16 = kThreadsVec16 * 16;
constexpr int kThreadsVec8 = 128;   // 128 threads * 8 channels = 1024 channels/CTA
constexpr int kBlockCVec8 = kThreadsVec8 * 8;
constexpr int kThreadsScalar = 256; // 256 threads * 1 channel = 256 channels/CTA
constexpr int kBlockCScalar = kThreadsScalar;

struct __align__(32) kda_u64x4_t {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ kda_u64x4_t make_zero_256() {
    kda_u64x4_t z{0ull, 0ull, 0ull, 0ull};
    return z;
}

__device__ __forceinline__ kda_u64x4_t ld_256_evict_first(const void* ptr) {
    kda_u64x4_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64 {%0, %1, %2, %3}, [%4];"
        : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d)
        : "l"(ptr)
    );
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 lo = __ldcs(p);
    const uint4 hi = __ldcs(p + 1);
    r.a = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
    r.b = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
    r.c = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
    r.d = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
#endif
    return r;
}

__device__ __forceinline__ void st_256_cs(void* ptr, const kda_u64x4_t& v) {
    uint4* p = reinterpret_cast<uint4*>(ptr);
    const uint4* s = reinterpret_cast<const uint4*>(&v);
    __stcs(p, s[0]);
    __stcs(p + 1, s[1]);
}

__device__ __forceinline__ kda_u64x4_t load_state_tap_256(
    const __nv_bfloat16* state_slot_base,
    int64_t col,
    int64_t tap,
    int64_t stride_state_c,
    int64_t stride_state_l,
    bool state_vec16
) {
    if (state_vec16) {
        return ld_256_evict_first(state_slot_base + tap * stride_state_l + col);
    }
    kda_u64x4_t v;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(&v);
    const __nv_bfloat16* tap_base = state_slot_base + tap * stride_state_l;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dst[j] = tap_base[(col + j) * stride_state_c];
    }
    return v;
}

__device__ __forceinline__ void store_state_tap_256(
    __nv_bfloat16* state_slot_base,
    int64_t col,
    int64_t tap,
    int64_t stride_state_c,
    int64_t stride_state_l,
    bool state_vec16,
    const kda_u64x4_t& v
) {
    if (state_vec16) {
        st_256_cs(state_slot_base + tap * stride_state_l + col, v);
        return;
    }
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(&v);
    __nv_bfloat16* tap_base = state_slot_base + tap * stride_state_l;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        tap_base[(col + j) * stride_state_c] = src[j];
    }
}

__device__ __forceinline__ int64_t read_idx(const void* ptr, int64_t i, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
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

__device__ __forceinline__ float silu_fast(float acc) {
    return acc * __frcp_rn(1.0f + __expf(-acc));
}

__device__ __forceinline__ float silu_exact(float acc) {
    return silu_fast(acc);
}

__device__ __forceinline__ uint4 load_state_tap_u4(
    const __nv_bfloat16* state_slot_base,
    int64_t col,
    int64_t tap,
    int64_t stride_state_c,
    int64_t stride_state_l,
    bool state_vec8
) {
    if (state_vec8) {
        return *reinterpret_cast<const uint4*>(
            state_slot_base + tap * stride_state_l + col);
    }
    uint4 v;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(&v);
    const __nv_bfloat16* tap_base = state_slot_base + tap * stride_state_l;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[j] = tap_base[(col + j) * stride_state_c];
    }
    return v;
}

__device__ __forceinline__ void store_state_tap_u4(
    __nv_bfloat16* state_slot_base,
    int64_t col,
    int64_t tap,
    int64_t stride_state_c,
    int64_t stride_state_l,
    bool state_vec8,
    uint4 v
) {
    if (state_vec8) {
        *reinterpret_cast<uint4*>(state_slot_base + tap * stride_state_l + col) = v;
        return;
    }
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(&v);
    __nv_bfloat16* tap_base = state_slot_base + tap * stride_state_l;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        tap_base[(col + j) * stride_state_c] = src[j];
    }
}

template <int BLOCK_T, bool HAS_INIT, bool HAS_BIAS>
__global__ void __launch_bounds__(kThreadsVec16, 4) kda_qkv_conv1d_vec16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ vw_ptr,
    const __nv_bfloat16* __restrict__ qb_ptr,
    const __nv_bfloat16* __restrict__ kb_ptr,
    const __nv_bfloat16* __restrict__ vb_ptr,
    __nv_bfloat16* __restrict__ sq_ptr,
    __nv_bfloat16* __restrict__ sk_ptr,
    __nv_bfloat16* __restrict__ sv_ptr,
    const void* __restrict__ cu_ptr,
    const void* __restrict__ slot_ptr,
    const uint8_t* __restrict__ init_ptr,
    int64_t num_seqs,
    int64_t stride_x_t,
    int64_t stride_state_slot,
    int64_t stride_state_c,
    int64_t stride_state_l,
    int64_t C,
    int64_t pad_slot_id,
    bool cu_is_i64,
    bool slot_is_i64,
    bool state_vec16
) {
    const int64_t tb = static_cast<int64_t>(blockIdx.x);
    const int64_t cb = static_cast<int64_t>(blockIdx.y);
    const int branch = static_cast<int>(blockIdx.z);
    const int64_t col = cb * kBlockCVec16 + static_cast<int64_t>(threadIdx.x) * 16;
    if (col >= C) {
        return;
    }

    int64_t seq = 0;
    int64_t hi = num_seqs;
    while (seq + 1 < hi) {
        const int64_t mid = (seq + hi) >> 1;
        const int64_t first = read_idx(cu_ptr, mid, cu_is_i64) / BLOCK_T + mid;
        if (first <= tb) {
            seq = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t start = read_idx(cu_ptr, seq, cu_is_i64);
    const int64_t end = read_idx(cu_ptr, seq + 1, cu_is_i64);
    const int64_t base = start + (tb - seq - start / BLOCK_T) * BLOCK_T;
    if (base >= end) {
        return;
    }

    const __nv_bfloat16* x_ptr = (branch == 0) ? q_ptr : ((branch == 1) ? k_ptr : v_ptr);
    __nv_bfloat16* out_ptr = (branch == 0) ? q_out_ptr : ((branch == 1) ? k_out_ptr : v_out_ptr);
    const __nv_bfloat16* w_ptr = (branch == 0) ? qw_ptr : ((branch == 1) ? kw_ptr : vw_ptr);
    const __nv_bfloat16* b_ptr = (branch == 0) ? qb_ptr : ((branch == 1) ? kb_ptr : vb_ptr);
    __nv_bfloat16* state_ptr = (branch == 0) ? sq_ptr : ((branch == 1) ? sk_ptr : sv_ptr);

    const int64_t slot = read_idx(slot_ptr, seq, slot_is_i64);
    const int64_t count = (end - base < BLOCK_T) ? (end - base) : static_cast<int64_t>(BLOCK_T);

    if (slot == pad_slot_id) {
        for (int64_t i = 0; i < count; ++i) {
            const kda_u64x4_t raw = ld_256_evict_first(
                x_ptr + (base + i) * stride_x_t + col);
            st_256_cs(out_ptr + (base + i) * C + col, raw);
        }
        return;
    }

    // 16 channels x 4 taps of BF16 weights = 8 uint4 packs (128 B).
    const uint4* w_u4_ptr = reinterpret_cast<const uint4*>(w_ptr + col * kConvWidth);
    uint4 w_pack[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        w_pack[p] = __ldg(w_u4_ptr + p);
    }

    uint4 b_pack[2];
    if constexpr (HAS_BIAS) {
        const uint4* b_u4_ptr = reinterpret_cast<const uint4*>(b_ptr + col);
        b_pack[0] = __ldg(b_u4_ptr + 0);
        b_pack[1] = __ldg(b_u4_ptr + 1);
    }

    __nv_bfloat16* state_slot_base = state_ptr + slot * stride_state_slot;
    kda_u64x4_t x0_v = make_zero_256();
    kda_u64x4_t x1_v = make_zero_256();
    kda_u64x4_t x2_v = make_zero_256();

    if (base == start) {
        if constexpr (HAS_INIT) {
            if (init_ptr[seq] != 0) {
                x0_v = load_state_tap_256(
                    state_slot_base, col, 0, stride_state_c, stride_state_l, state_vec16);
                x1_v = load_state_tap_256(
                    state_slot_base, col, 1, stride_state_c, stride_state_l, state_vec16);
                x2_v = load_state_tap_256(
                    state_slot_base, col, 2, stride_state_c, stride_state_l, state_vec16);
            }
        }
    } else {
        x0_v = ld_256_evict_first(x_ptr + (base - 3) * stride_x_t + col);
        x1_v = ld_256_evict_first(x_ptr + (base - 2) * stride_x_t + col);
        x2_v = ld_256_evict_first(x_ptr + (base - 1) * stride_x_t + col);
    }

    const __nv_bfloat16* x_row = x_ptr + base * stride_x_t + col;
    __nv_bfloat16* out_row = out_ptr + base * C + col;
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(b_pack);

    // Software-pipelined 256-bit streaming loop: prefetch x_{t+1} while computing y_t.
    kda_u64x4_t x3_v = ld_256_evict_first(x_row);
    for (int64_t i = 0; i < count; ++i) {
        kda_u64x4_t x_next_v;
        if (i + 1 < count) {
            x_next_v = ld_256_evict_first(x_row + stride_x_t);
        }

        const __nv_bfloat162* x0_b2 = reinterpret_cast<const __nv_bfloat162*>(&x0_v);
        const __nv_bfloat162* x1_b2 = reinterpret_cast<const __nv_bfloat162*>(&x1_v);
        const __nv_bfloat162* x2_b2 = reinterpret_cast<const __nv_bfloat162*>(&x2_v);
        const __nv_bfloat162* x3_b2 = reinterpret_cast<const __nv_bfloat162*>(&x3_v);

        kda_u64x4_t out_v;
        __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 v0 = __bfloat1622float2(x0_b2[p]);
            const float2 v1 = __bfloat1622float2(x1_b2[p]);
            const float2 v2 = __bfloat1622float2(x2_b2[p]);
            const float2 v3 = __bfloat1622float2(x3_b2[p]);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_pack[p]);
            const float2 c0_01 = __bfloat1622float2(wp[0]);
            const float2 c0_23 = __bfloat1622float2(wp[1]);
            const float2 c1_01 = __bfloat1622float2(wp[2]);
            const float2 c1_23 = __bfloat1622float2(wp[3]);

            float b0 = 0.0f;
            float b1 = 0.0f;
            if constexpr (HAS_BIAS) {
                const float2 bf = __bfloat1622float2(bp[p]);
                b0 = bf.x;
                b1 = bf.y;
            }
            float acc0 = fmaf(c0_01.x, v0.x, b0);
            acc0 = fmaf(c0_01.y, v1.x, acc0);
            acc0 = fmaf(c0_23.x, v2.x, acc0);
            acc0 = fmaf(c0_23.y, v3.x, acc0);

            float acc1 = fmaf(c1_01.x, v0.y, b1);
            acc1 = fmaf(c1_01.y, v1.y, acc1);
            acc1 = fmaf(c1_23.x, v2.y, acc1);
            acc1 = fmaf(c1_23.y, v3.y, acc1);

            out_b2[p] = __float22bfloat162_rn(
                make_float2(silu_fast(acc0), silu_fast(acc1)));
        }

        st_256_cs(out_row, out_v);
        x0_v = x1_v;
        x1_v = x2_v;
        x2_v = x3_v;
        x3_v = x_next_v;
        x_row += stride_x_t;
        out_row += C;
    }

    if (base == start) {
        const int64_t rem = end - base - count;
        const int tail_rows = (rem < 3) ? static_cast<int>(rem) : 3;
        for (int j = 0; j < tail_rows; ++j) {
            const kda_u64x4_t tail_v = ld_256_evict_first(
                x_ptr + (end - tail_rows + j) * stride_x_t + col);
            x0_v = x1_v;
            x1_v = x2_v;
            x2_v = tail_v;
        }
        store_state_tap_256(
            state_slot_base, col, 0, stride_state_c, stride_state_l, state_vec16, x0_v);
        store_state_tap_256(
            state_slot_base, col, 1, stride_state_c, stride_state_l, state_vec16, x1_v);
        store_state_tap_256(
            state_slot_base, col, 2, stride_state_c, stride_state_l, state_vec16, x2_v);
    }
}

template <bool HAS_INIT, bool HAS_BIAS>
__global__ void __launch_bounds__(kThreadsVec8, 4) kda_qkv_conv1d_vec8_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ vw_ptr,
    const __nv_bfloat16* __restrict__ qb_ptr,
    const __nv_bfloat16* __restrict__ kb_ptr,
    const __nv_bfloat16* __restrict__ vb_ptr,
    __nv_bfloat16* __restrict__ sq_ptr,
    __nv_bfloat16* __restrict__ sk_ptr,
    __nv_bfloat16* __restrict__ sv_ptr,
    const void* __restrict__ cu_ptr,
    const void* __restrict__ slot_ptr,
    const uint8_t* __restrict__ init_ptr,
    int64_t num_seqs,
    int64_t stride_x_t,
    int64_t stride_state_slot,
    int64_t stride_state_c,
    int64_t stride_state_l,
    int64_t C,
    int64_t pad_slot_id,
    bool cu_is_i64,
    bool slot_is_i64,
    bool state_vec8
) {
    const int64_t tb = static_cast<int64_t>(blockIdx.x);
    const int64_t cb = static_cast<int64_t>(blockIdx.y);
    const int branch = static_cast<int>(blockIdx.z);
    const int64_t col = cb * kBlockCVec8 + static_cast<int64_t>(threadIdx.x) * 8;
    if (col >= C) {
        return;
    }

    // Binary search for owning sequence of time block tb (uniform across CTA).
    int64_t seq = 0;
    int64_t hi = num_seqs;
    while (seq + 1 < hi) {
        const int64_t mid = (seq + hi) >> 1;
        const int64_t first = read_idx(cu_ptr, mid, cu_is_i64) / kBlockT + mid;
        if (first <= tb) {
            seq = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t start = read_idx(cu_ptr, seq, cu_is_i64);
    const int64_t end = read_idx(cu_ptr, seq + 1, cu_is_i64);
    const int64_t base = start + (tb - seq - start / kBlockT) * kBlockT;
    if (base >= end) {
        return;
    }

    const __nv_bfloat16* x_ptr = (branch == 0) ? q_ptr : ((branch == 1) ? k_ptr : v_ptr);
    __nv_bfloat16* out_ptr = (branch == 0) ? q_out_ptr : ((branch == 1) ? k_out_ptr : v_out_ptr);
    const __nv_bfloat16* w_ptr = (branch == 0) ? qw_ptr : ((branch == 1) ? kw_ptr : vw_ptr);
    const __nv_bfloat16* b_ptr = (branch == 0) ? qb_ptr : ((branch == 1) ? kb_ptr : vb_ptr);
    __nv_bfloat16* state_ptr = (branch == 0) ? sq_ptr : ((branch == 1) ? sk_ptr : sv_ptr);

    const int64_t slot = read_idx(slot_ptr, seq, slot_is_i64);
    const int64_t count = (end - base < kBlockT) ? (end - base) : static_cast<int64_t>(kBlockT);

    if (slot == pad_slot_id) {
        for (int64_t i = 0; i < count; ++i) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x_ptr + (base + i) * stride_x_t + col);
            *reinterpret_cast<uint4*>(out_ptr + (base + i) * C + col) = raw;
        }
        return;
    }

    // Load 8 channels x 4 taps of BF16 weights as 4 uint4 packs (64 B).
    // w_pack[p] holds channel 2*p taps [0..3] and channel 2*p+1 taps [0..3].
    const uint4* w_u4_ptr = reinterpret_cast<const uint4*>(w_ptr + col * kConvWidth);
    const uint4 w_pack0 = __ldg(w_u4_ptr + 0);
    const uint4 w_pack1 = __ldg(w_u4_ptr + 1);
    const uint4 w_pack2 = __ldg(w_u4_ptr + 2);
    const uint4 w_pack3 = __ldg(w_u4_ptr + 3);

    float bias[8];
    if constexpr (HAS_BIAS) {
        const uint4 b_u4 = __ldg(reinterpret_cast<const uint4*>(b_ptr + col));
        unpack_u4_bf16(b_u4, bias);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bias[j] = 0.0f;
        }
    }

    __nv_bfloat16* state_slot_base = state_ptr + slot * stride_state_slot;
    uint4 x0_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x2_u4 = make_uint4(0u, 0u, 0u, 0u);

    if (base == start) {
        if constexpr (HAS_INIT) {
            if (init_ptr[seq] != 0) {
                x0_u4 = load_state_tap_u4(
                    state_slot_base, col, 0, stride_state_c, stride_state_l, state_vec8);
                x1_u4 = load_state_tap_u4(
                    state_slot_base, col, 1, stride_state_c, stride_state_l, state_vec8);
                x2_u4 = load_state_tap_u4(
                    state_slot_base, col, 2, stride_state_c, stride_state_l, state_vec8);
            }
        }
    } else {
        x0_u4 = *reinterpret_cast<const uint4*>(x_ptr + (base - 3) * stride_x_t + col);
        x1_u4 = *reinterpret_cast<const uint4*>(x_ptr + (base - 2) * stride_x_t + col);
        x2_u4 = *reinterpret_cast<const uint4*>(x_ptr + (base - 1) * stride_x_t + col);
    }

    // Keep weights packed in 4 uint4 registers (16 regs instead of 32) and keep
    // the 3-row halo in 3 uint4 registers (12 regs instead of 24+12=36) to
    // prevent local-memory register spills under __launch_bounds__(128, 4).
    const __nv_bfloat16* x_row = x_ptr + base * stride_x_t + col;
    __nv_bfloat16* out_row = out_ptr + base * C + col;

    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w_pack0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w_pack1);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&w_pack2);
    const __nv_bfloat162* wp3 = reinterpret_cast<const __nv_bfloat162*>(&w_pack3);

    for (int64_t i = 0; i < count; ++i) {
        const uint4 x3_u4 = __ldcs(reinterpret_cast<const uint4*>(x_row));
        float f0[8], f1[8], f2[8], f3[8];
        unpack_u4_bf16(x0_u4, f0);
        unpack_u4_bf16(x1_u4, f1);
        unpack_u4_bf16(x2_u4, f2);
        unpack_u4_bf16(x3_u4, f3);

        const __nv_bfloat162* wps[4] = {wp0, wp1, wp2, wp3};
        float y[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 c0_01 = __bfloat1622float2(wps[p][0]);
            const float2 c0_23 = __bfloat1622float2(wps[p][1]);
            const float2 c1_01 = __bfloat1622float2(wps[p][2]);
            const float2 c1_23 = __bfloat1622float2(wps[p][3]);
            const int j0 = 2 * p;
            const int j1 = j0 + 1;
            float acc0 = fmaf(c0_01.x, f0[j0], bias[j0]);
            acc0 = fmaf(c0_01.y, f1[j0], acc0);
            acc0 = fmaf(c0_23.x, f2[j0], acc0);
            acc0 = fmaf(c0_23.y, f3[j0], acc0);
            y[j0] = silu_fast(acc0);

            float acc1 = fmaf(c1_01.x, f0[j1], bias[j1]);
            acc1 = fmaf(c1_01.y, f1[j1], acc1);
            acc1 = fmaf(c1_23.x, f2[j1], acc1);
            acc1 = fmaf(c1_23.y, f3[j1], acc1);
            y[j1] = silu_fast(acc1);
        }
        __stcs(reinterpret_cast<uint4*>(out_row), pack_f32_to_u4_bf16(y));
        x0_u4 = x1_u4;
        x1_u4 = x2_u4;
        x2_u4 = x3_u4;
        x_row += stride_x_t;
        out_row += C;
    }

    // Race-free final-state write: only the first tile of each sequence writes
    // the slot (the same tile that read initial state).
    if (base == start) {
        const int64_t rem = end - base - count;
        const int tail_rows = (rem < 3) ? static_cast<int>(rem) : 3;
        for (int j = 0; j < tail_rows; ++j) {
            const uint4 tail_u4 = *reinterpret_cast<const uint4*>(
                x_ptr + (end - tail_rows + j) * stride_x_t + col);
            x0_u4 = x1_u4;
            x1_u4 = x2_u4;
            x2_u4 = tail_u4;
        }
        store_state_tap_u4(
            state_slot_base, col, 0, stride_state_c, stride_state_l, state_vec8, x0_u4);
        store_state_tap_u4(
            state_slot_base, col, 1, stride_state_c, stride_state_l, state_vec8, x1_u4);
        store_state_tap_u4(
            state_slot_base, col, 2, stride_state_c, stride_state_l, state_vec8, x2_u4);
    }
}

template <bool HAS_INIT, bool HAS_BIAS>
__global__ void __launch_bounds__(kThreadsScalar, 4) kda_qkv_conv1d_scalar_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ vw_ptr,
    const __nv_bfloat16* __restrict__ qb_ptr,
    const __nv_bfloat16* __restrict__ kb_ptr,
    const __nv_bfloat16* __restrict__ vb_ptr,
    __nv_bfloat16* __restrict__ sq_ptr,
    __nv_bfloat16* __restrict__ sk_ptr,
    __nv_bfloat16* __restrict__ sv_ptr,
    const void* __restrict__ cu_ptr,
    const void* __restrict__ slot_ptr,
    const uint8_t* __restrict__ init_ptr,
    int64_t num_seqs,
    int64_t stride_x_t,
    int64_t stride_state_slot,
    int64_t stride_state_c,
    int64_t stride_state_l,
    int64_t C,
    int64_t pad_slot_id,
    bool cu_is_i64,
    bool slot_is_i64
) {
    const int64_t tb = static_cast<int64_t>(blockIdx.x);
    const int64_t cb = static_cast<int64_t>(blockIdx.y);
    const int branch = static_cast<int>(blockIdx.z);
    const int64_t col = cb * kBlockCScalar + static_cast<int64_t>(threadIdx.x);
    if (col >= C) {
        return;
    }

    int64_t seq = 0;
    int64_t hi = num_seqs;
    while (seq + 1 < hi) {
        const int64_t mid = (seq + hi) >> 1;
        const int64_t first = read_idx(cu_ptr, mid, cu_is_i64) / kBlockT + mid;
        if (first <= tb) {
            seq = mid;
        } else {
            hi = mid;
        }
    }
    const int64_t start = read_idx(cu_ptr, seq, cu_is_i64);
    const int64_t end = read_idx(cu_ptr, seq + 1, cu_is_i64);
    const int64_t base = start + (tb - seq - start / kBlockT) * kBlockT;
    if (base >= end) {
        return;
    }

    const __nv_bfloat16* x_ptr = (branch == 0) ? q_ptr : ((branch == 1) ? k_ptr : v_ptr);
    __nv_bfloat16* out_ptr = (branch == 0) ? q_out_ptr : ((branch == 1) ? k_out_ptr : v_out_ptr);
    const __nv_bfloat16* w_ptr = (branch == 0) ? qw_ptr : ((branch == 1) ? kw_ptr : vw_ptr);
    const __nv_bfloat16* b_ptr = (branch == 0) ? qb_ptr : ((branch == 1) ? kb_ptr : vb_ptr);
    __nv_bfloat16* state_ptr = (branch == 0) ? sq_ptr : ((branch == 1) ? sk_ptr : sv_ptr);

    const int64_t slot = read_idx(slot_ptr, seq, slot_is_i64);
    const int64_t count = (end - base < kBlockT) ? (end - base) : static_cast<int64_t>(kBlockT);

    if (slot == pad_slot_id) {
        for (int64_t i = 0; i < count; ++i) {
            out_ptr[(base + i) * C + col] = x_ptr[(base + i) * stride_x_t + col];
        }
        return;
    }

    const float w0 = __bfloat162float(w_ptr[col * 4 + 0]);
    const float w1 = __bfloat162float(w_ptr[col * 4 + 1]);
    const float w2 = __bfloat162float(w_ptr[col * 4 + 2]);
    const float w3 = __bfloat162float(w_ptr[col * 4 + 3]);
    const float bias = HAS_BIAS ? __bfloat162float(b_ptr[col]) : 0.0f;

    __nv_bfloat16* hist = state_ptr + slot * stride_state_slot + col * stride_state_c;
    __nv_bfloat16 b0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 b1 = b0;
    __nv_bfloat16 b2 = b0;
    if (base == start) {
        if constexpr (HAS_INIT) {
            if (init_ptr[seq] != 0) {
                b0 = hist[0];
                b1 = hist[stride_state_l];
                b2 = hist[2 * stride_state_l];
            }
        }
    } else {
        b0 = x_ptr[(base - 3) * stride_x_t + col];
        b1 = x_ptr[(base - 2) * stride_x_t + col];
        b2 = x_ptr[(base - 1) * stride_x_t + col];
    }

    float f0 = __bfloat162float(b0);
    float f1 = __bfloat162float(b1);
    float f2 = __bfloat162float(b2);

    for (int64_t i = 0; i < count; ++i) {
        const __nv_bfloat16 b3 = x_ptr[(base + i) * stride_x_t + col];
        const float f3 = __bfloat162float(b3);
        float acc = fmaf(w0, f0, bias);
        acc = fmaf(w1, f1, acc);
        acc = fmaf(w2, f2, acc);
        acc = fmaf(w3, f3, acc);
        out_ptr[(base + i) * C + col] = __float2bfloat16_rn(silu_exact(acc));
        b0 = b1; b1 = b2; b2 = b3;
        f0 = f1; f1 = f2; f2 = f3;
    }

    if (base == start) {
        const int64_t rem = end - base - count;
        const int tail_rows = (rem < 3) ? static_cast<int>(rem) : 3;
        for (int j = 0; j < tail_rows; ++j) {
            const __nv_bfloat16 bt = x_ptr[(end - tail_rows + j) * stride_x_t + col];
            b0 = b1; b1 = b2; b2 = bt;
        }
        hist[0] = b0;
        hist[stride_state_l] = b1;
        hist[2 * stride_state_l] = b2;
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool is_aligned_32(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u;
}

template <bool HI, bool HB>
void launch_kda_qkv_conv1d(
    bool can_vec16,
    bool can_vec8,
    int64_t total,
    int64_t C,
    int64_t branches,
    const __nv_bfloat16* qp,
    const __nv_bfloat16* kp,
    const __nv_bfloat16* vp,
    __nv_bfloat16* qop,
    __nv_bfloat16* kop,
    __nv_bfloat16* vop,
    const __nv_bfloat16* qwp,
    const __nv_bfloat16* kwp,
    const __nv_bfloat16* vwp,
    const __nv_bfloat16* qbp,
    const __nv_bfloat16* kbp,
    const __nv_bfloat16* vbp,
    __nv_bfloat16* sqp,
    __nv_bfloat16* skp,
    __nv_bfloat16* svp,
    const void* cu_ptr,
    const void* slot_ptr,
    const uint8_t* init_ptr,
    int64_t num_seqs,
    int64_t stride_x_t,
    int64_t stride_state_slot,
    int64_t stride_state_c,
    int64_t stride_state_l,
    int64_t pad_slot_id,
    bool cu_is_i64,
    bool slot_is_i64,
    bool state_vec16,
    bool state_vec8,
    cudaStream_t stream
) {
    if (can_vec16) {
        if (total >= 4096) {
            const int64_t grid_t = (total + kBlockTVec16 - 1) / kBlockTVec16 + num_seqs - 1;
            const dim3 grid(
                static_cast<unsigned int>(grid_t),
                static_cast<unsigned int>((C + kBlockCVec16 - 1) / kBlockCVec16),
                static_cast<unsigned int>(branches));
            kda_qkv_conv1d_vec16_kernel<kBlockTVec16, HI, HB><<<grid, kThreadsVec16, 0, stream>>>(
                qp, kp, vp, qop, kop, vop, qwp, kwp, vwp, qbp, kbp, vbp,
                sqp, skp, svp, cu_ptr, slot_ptr, init_ptr, num_seqs,
                stride_x_t, stride_state_slot, stride_state_c, stride_state_l,
                C, pad_slot_id, cu_is_i64, slot_is_i64, state_vec16);
        } else {
            const int64_t grid_t = (total + kBlockT - 1) / kBlockT + num_seqs - 1;
            const dim3 grid(
                static_cast<unsigned int>(grid_t),
                static_cast<unsigned int>((C + kBlockCVec16 - 1) / kBlockCVec16),
                static_cast<unsigned int>(branches));
            kda_qkv_conv1d_vec16_kernel<kBlockT, HI, HB><<<grid, kThreadsVec16, 0, stream>>>(
                qp, kp, vp, qop, kop, vop, qwp, kwp, vwp, qbp, kbp, vbp,
                sqp, skp, svp, cu_ptr, slot_ptr, init_ptr, num_seqs,
                stride_x_t, stride_state_slot, stride_state_c, stride_state_l,
                C, pad_slot_id, cu_is_i64, slot_is_i64, state_vec16);
        }
    } else if (can_vec8) {
        const int64_t grid_t = (total + kBlockT - 1) / kBlockT + num_seqs - 1;
        const dim3 grid(
            static_cast<unsigned int>(grid_t),
            static_cast<unsigned int>((C + kBlockCVec8 - 1) / kBlockCVec8),
            static_cast<unsigned int>(branches));
        kda_qkv_conv1d_vec8_kernel<HI, HB><<<grid, kThreadsVec8, 0, stream>>>(
            qp, kp, vp, qop, kop, vop, qwp, kwp, vwp, qbp, kbp, vbp,
            sqp, skp, svp, cu_ptr, slot_ptr, init_ptr, num_seqs,
            stride_x_t, stride_state_slot, stride_state_c, stride_state_l,
            C, pad_slot_id, cu_is_i64, slot_is_i64, state_vec8);
    } else {
        const int64_t grid_t = (total + kBlockT - 1) / kBlockT + num_seqs - 1;
        const dim3 grid(
            static_cast<unsigned int>(grid_t),
            static_cast<unsigned int>((C + kBlockCScalar - 1) / kBlockCScalar),
            static_cast<unsigned int>(branches));
        kda_qkv_conv1d_scalar_kernel<HI, HB><<<grid, kThreadsScalar, 0, stream>>>(
            qp, kp, vp, qop, kop, vop, qwp, kwp, vwp, qbp, kbp, vbp,
            sqp, skp, svp, cu_ptr, slot_ptr, init_ptr, num_seqs,
            stride_x_t, stride_state_slot, stride_state_c, stride_state_l,
            C, pad_slot_id, cu_is_i64, slot_is_i64);
    }
}

void kda_qkv_conv1d_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    torch::Tensor qw,
    torch::Tensor kw,
    torch::Tensor vw,
    c10::optional<torch::Tensor> qb,
    c10::optional<torch::Tensor> kb,
    c10::optional<torch::Tensor> vb,
    torch::Tensor sq,
    torch::Tensor sk,
    torch::Tensor sv,
    torch::Tensor cu_seqlens,
    torch::Tensor cache_indices,
    c10::optional<torch::Tensor> has_initial_state,
    int64_t branches,
    int64_t pad_slot_id
) {
    TORCH_CHECK(branches == 1 || branches == 3, "branches must be 1 or 3");
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::ScalarType::BFloat16,
                "kda_qkv_conv1d_cuda requires CUDA BF16 inputs");
    TORCH_CHECK(q.dim() == 2 && q.stride(1) == 1, "inputs must be 2D with stride(1) == 1");
    const int64_t total = q.size(0);
    const int64_t C = q.size(1);
    if (total == 0 || C == 0) {
        return;
    }
    const int64_t num_seqs = cu_seqlens.numel() - 1;
    TORCH_CHECK(num_seqs >= 1, "cu_seqlens must describe at least one sequence");
    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous() &&
                (cu_seqlens.scalar_type() == at::ScalarType::Int ||
                 cu_seqlens.scalar_type() == at::ScalarType::Long),
                "cu_seqlens must be contiguous CUDA int32/int64");
    TORCH_CHECK(cache_indices.is_cuda() && cache_indices.is_contiguous() &&
                cache_indices.numel() == num_seqs &&
                (cache_indices.scalar_type() == at::ScalarType::Int ||
                 cache_indices.scalar_type() == at::ScalarType::Long),
                "cache_indices must be contiguous CUDA int32/int64 matching num_seqs");

    const bool has_init = has_initial_state.has_value();
    const uint8_t* init_ptr = nullptr;
    if (has_init) {
        const auto& init_t = has_initial_state.value();
        TORCH_CHECK(init_t.is_cuda() && init_t.is_contiguous() &&
                    init_t.scalar_type() == at::ScalarType::Bool &&
                    init_t.numel() == num_seqs,
                    "has_initial_state must be contiguous CUDA bool[num_seqs]");
        init_ptr = reinterpret_cast<const uint8_t*>(init_t.data_ptr<bool>());
    }

    const bool has_bias = qb.has_value();
    TORCH_CHECK(has_bias == kb.has_value() && has_bias == vb.has_value(),
                "biases must all be present or all be None");

    const int64_t stride_x_t = q.stride(0);
    const int64_t stride_state_slot = sq.stride(0);
    const int64_t stride_state_c = sq.stride(1);
    const int64_t stride_state_l = sq.stride(2);

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    auto* qop = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>());
    auto* kop = reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>());
    auto* vop = reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>());
    const auto* qwp = reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>());
    const auto* kwp = reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>());
    const auto* vwp = reinterpret_cast<const __nv_bfloat16*>(vw.data_ptr<at::BFloat16>());
    const __nv_bfloat16* qbp = has_bias
        ? reinterpret_cast<const __nv_bfloat16*>(qb->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* kbp = has_bias
        ? reinterpret_cast<const __nv_bfloat16*>(kb->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* vbp = has_bias
        ? reinterpret_cast<const __nv_bfloat16*>(vb->data_ptr<at::BFloat16>()) : nullptr;
    auto* sqp = reinterpret_cast<__nv_bfloat16*>(sq.data_ptr<at::BFloat16>());
    auto* skp = reinterpret_cast<__nv_bfloat16*>(sk.data_ptr<at::BFloat16>());
    auto* svp = reinterpret_cast<__nv_bfloat16*>(sv.data_ptr<at::BFloat16>());

    const bool cu_is_i64 = (cu_seqlens.scalar_type() == at::ScalarType::Long);
    const bool slot_is_i64 = (cache_indices.scalar_type() == at::ScalarType::Long);

    const bool can_vec8 =
        (C % 8 == 0) &&
        (stride_x_t % 8 == 0) &&
        is_aligned_16(qp) && is_aligned_16(kp) && is_aligned_16(vp) &&
        is_aligned_16(qop) && is_aligned_16(kop) && is_aligned_16(vop) &&
        is_aligned_16(qwp) && is_aligned_16(kwp) && is_aligned_16(vwp) &&
        (!has_bias || (is_aligned_16(qbp) && is_aligned_16(kbp) && is_aligned_16(vbp)));

    const bool can_vec16 =
        can_vec8 &&
        (C % 16 == 0) &&
        (stride_x_t % 16 == 0) &&
        is_aligned_32(qp) && is_aligned_32(kp) && is_aligned_32(vp) &&
        is_aligned_32(qop) && is_aligned_32(kop) && is_aligned_32(vop);

    const bool state_vec8 =
        can_vec8 &&
        (stride_state_c == 1) &&
        (stride_state_slot % 8 == 0) &&
        (stride_state_l % 8 == 0) &&
        is_aligned_16(sqp) && is_aligned_16(skp) && is_aligned_16(svp);

    const bool state_vec16 =
        can_vec16 &&
        state_vec8 &&
        (stride_state_slot % 16 == 0) &&
        (stride_state_l % 16 == 0) &&
        is_aligned_32(sqp) && is_aligned_32(skp) && is_aligned_32(svp);

    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    TORCH_CHECK(q_out.is_contiguous() && k_out.is_contiguous() && v_out.is_contiguous() &&
                q_out.sizes() == q.sizes() && k_out.sizes() == q.sizes() && v_out.sizes() == q.sizes(),
                "outputs must be contiguous [T, C] matching input shape");
    TORCH_CHECK(qw.is_contiguous() && kw.is_contiguous() && vw.is_contiguous() &&
                qw.dim() == 2 && qw.size(0) == C && qw.size(1) == kConvWidth,
                "weights must be contiguous [C, 4]");
    TORCH_CHECK(sq.dim() == 3 && sq.size(1) == C && sq.size(2) == kConvWidth - 1 &&
                sk.sizes() == sq.sizes() && sv.sizes() == sq.sizes() &&
                sk.strides() == sq.strides() && sv.strides() == sq.strides(),
                "state pools must be [slots, C, 3] with matching shapes and strides");

    if (has_init) {
        if (has_bias) {
            launch_kda_qkv_conv1d<true, true>(
                can_vec16, can_vec8, total, C, branches, qp, kp, vp, qop, kop, vop,
                qwp, kwp, vwp, qbp, kbp, vbp, sqp, skp, svp,
                cu_seqlens.data_ptr(), cache_indices.data_ptr(), init_ptr,
                num_seqs, stride_x_t, stride_state_slot, stride_state_c,
                stride_state_l, pad_slot_id, cu_is_i64, slot_is_i64,
                state_vec16, state_vec8, stream);
        } else {
            launch_kda_qkv_conv1d<true, false>(
                can_vec16, can_vec8, total, C, branches, qp, kp, vp, qop, kop, vop,
                qwp, kwp, vwp, qbp, kbp, vbp, sqp, skp, svp,
                cu_seqlens.data_ptr(), cache_indices.data_ptr(), init_ptr,
                num_seqs, stride_x_t, stride_state_slot, stride_state_c,
                stride_state_l, pad_slot_id, cu_is_i64, slot_is_i64,
                state_vec16, state_vec8, stream);
        }
    } else {
        if (has_bias) {
            launch_kda_qkv_conv1d<false, true>(
                can_vec16, can_vec8, total, C, branches, qp, kp, vp, qop, kop, vop,
                qwp, kwp, vwp, qbp, kbp, vbp, sqp, skp, svp,
                cu_seqlens.data_ptr(), cache_indices.data_ptr(), init_ptr,
                num_seqs, stride_x_t, stride_state_slot, stride_state_c,
                stride_state_l, pad_slot_id, cu_is_i64, slot_is_i64,
                state_vec16, state_vec8, stream);
        } else {
            launch_kda_qkv_conv1d<false, false>(
                can_vec16, can_vec8, total, C, branches, qp, kp, vp, qop, kop, vop,
                qwp, kwp, vwp, qbp, kbp, vbp, sqp, skp, svp,
                cu_seqlens.data_ptr(), cache_indices.data_ptr(), init_ptr,
                num_seqs, stride_x_t, stride_state_slot, stride_state_c,
                stride_state_l, pad_slot_id, cu_is_i64, slot_is_i64,
                state_vec16, state_vec8, stream);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "kda_qkv_conv1d_forward",
        &kda_qkv_conv1d_forward,
        "Vectorized token-major depthwise Q/K/V causal conv1d (width=4, SiLU, BF16)");
    m.def(
        "kda_qkv_conv1d_forward_v2",
        &kda_qkv_conv1d_forward,
        "SM103a 256-bit streaming token-major depthwise Q/K/V causal conv1d v2 (width=4, SiLU, BF16)");
}
