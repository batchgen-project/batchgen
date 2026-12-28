/*
 * Single-Pass Multi-Warp CUDA Block-Attention-Residual + RMSNorm (PDL).
 *
 * Replaces the 1-CTA two-pass serial Triton kernel for BF16 hidden sizes
 * H in [512, 8192] (multiple of 512) and num_bank_rows NB in [1, 8].
 *
 * Design:
 *   * SM90+ splits a token across four clustered 224-thread CTAs for H = 7168
 *     and B <= 16, or two clustered 448-thread CTAs for medium batches.
 *   * The general single-CTA path uses H / 16 threads per token. Each thread reads
 *     two uint4 vectors per bank row. Warps publish partial sums to shared
 *     memory, with one barrier for the scores and one for the final RMSNorm.
 *   * On SM90+, plain prefix mode waits before reading the dependent prefix.
 *     Add modes load the independent bank and prefix before waiting.
 *
 * Numerics match _attn_res_rmsnorm_kernel in attn_residual_triton.py:
 *   * ADD_MODE 0: plain prefix_sum
 *   * ADD_MODE 1: bf16(prefix_sum + add_src)
 *   * ADD_MODE 2: bf16(prefix_sum + (valid ? add_src[idx] : 0))
 *   * ADD_MODE 3: bf16(prefix_sum + bf16(add_src + add_src2))
 *   * Matches the BF16 boundary between depth-mix and RMSNorm.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <float.h>
#include <map>
#include <mutex>

namespace cg = cooperative_groups;

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 16;     // H <= 8192 -> 512 threads = 16 warps
constexpr int kMaxBankRows = 8;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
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

__device__ __forceinline__ void load_cw_8(const float* __restrict__ cw_ptr, int vec_idx, float out[8]) {
    const float4* cw4 = reinterpret_cast<const float4*>(cw_ptr + vec_idx * 8);
    const float4 a = __ldg(cw4);
    const float4 b = __ldg(cw4 + 1);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void accum_ssq_dot(
    uint4 v,
    const float cw[8],
    float& ssq,
    float& dot
) {
    float f[8];
    unpack_u4_bf16_to_f32(v, f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ssq = fmaf(f[i], f[i], ssq);
        dot = fmaf(f[i], cw[i], dot);
    }
}

__device__ __forceinline__ void fma_scaled_u4(uint4 v, float scale, float acc[8]) {
    float f[8];
    unpack_u4_bf16_to_f32(v, f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(scale, f[i], acc[i]);
    }
}

// One vector addition, including the BF16 store boundary of an unfused add.
__device__ __forceinline__ uint4 add_bf16(uint4 lhs, uint4 rhs) {
    float a[8], b[8];
    unpack_u4_bf16_to_f32(lhs, a);
    unpack_u4_bf16_to_f32(rhs, b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] += b[i];
    }
    return pack_f32_to_u4_bf16(a);
}

template <int ADD_MODE>
__device__ __forceinline__ uint4 residual_prefix(
    uint4 prefix, int vec, int64_t token,
    const __nv_bfloat16* add_src, int64_t stride_src,
    const __nv_bfloat16* add_src2, int64_t stride_src2,
    const int64_t* idx, const int32_t* valid,
    __nv_bfloat16* prefix_out, int64_t stride_out, bool write_prefix_out
) {
    if constexpr (ADD_MODE != 0) {
        if (ADD_MODE != 2 || valid[token] != 0) {
            const int64_t row = ADD_MODE == 2 ? idx[token] : token;
            uint4 add = reinterpret_cast<const uint4*>(add_src + row * stride_src)[vec];
            if constexpr (ADD_MODE == 3) {
                add = add_bf16(add, reinterpret_cast<const uint4*>(
                    add_src2 + token * stride_src2)[vec]);
            }
            prefix = add_bf16(prefix, add);
        }
        if (write_prefix_out) {
            reinterpret_cast<uint4*>(prefix_out + token * stride_out)[vec] = prefix;
        }
    }
    return prefix;
}

template <int NB>
__device__ __forceinline__ float row_softmax(float my_score, int lane_id) {
    // Warp max over lanes 0..NB (NB <= 8 -> 16-lane butterfly suffices).
    float max_score = my_score;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffffu, max_score, offset));
    }
    const float my_exp = (lane_id <= NB) ? expf(my_score - max_score) : 0.0f;
    float sum_exp = my_exp;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, offset);
    }
    return (lane_id <= NB) ? (my_exp / sum_exp) : 0.0f;
}

template <typename T>
__device__ __forceinline__ const T* pdl_acquire_ptr(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Bind pointers produced by the preceding PDL kernel to the post-wait SSA
    // stream so ptxas cannot hoist global loads above griddepcontrol.wait.
    asm volatile("" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

__device__ __forceinline__ uint4 load_bank_vector(const uint4* ptr) {
    uint4 value;
    // Volatile loads keep the score and mix passes from retaining a large bank.
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr) : "memory");
    return value;
}

__device__ __forceinline__ uint4 load_staged_bank_vector(const uint4* ptr) {
    uint4 value;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    // Force the mix pass to consume the staged bytes instead of retaining
    // every bank vector in registers across the score reductions.
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "r"(address) : "memory");
    return value;
}

template <int NB, int ADD_MODE, int MAX_THREADS, bool kStageBankInSmem = false>
__global__ void __launch_bounds__(MAX_THREADS, (kStageBankInSmem && MAX_THREADS == 448) ? 2 : 1) attn_res_rmsnorm_kernel(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* __restrict__ prefix_out_ptr,
    const __nv_bfloat16* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int H,
    bool write_prefix_out
) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int block_threads = blockDim.x;
    const int warp_id = tid / kWarpSize;
    const int lane_id = tid % kWarpSize;
    const int num_warps = block_threads / kWarpSize;

    // Two coalesced uint4 vector indices per thread (16 BF16 elements total).
    const int v0_idx = tid;
    const int v1_idx = tid + block_threads;

    float cw0[8], cw1[8];
    load_cw_8(cw_ptr, v0_idx, cw0);
    load_cw_8(cw_ptr, v1_idx, cw1);

    // Per-warp partial reductions for the NB+1 rows (bank 0..NB-1 and prefix NB).
    __shared__ float s_ssq[kMaxWarps][NB + 1];
    __shared__ float s_dot[kMaxWarps][NB + 1];
    __shared__ float s_norm_ss[kMaxWarps];

    // Stage raw BF16 vectors without changing the two-vector FMA order.
    // The two-pass specialization is used only above the device SMEM limit.
    extern __shared__ __align__(16) uint4 s_bank[];
    constexpr int CachedRows = NB <= 3 ? NB : (!kStageBankInSmem ? 3 : 1);
    uint4 b0[CachedRows];
    uint4 b1[CachedRows];
    uint4 last_b0 = {};
    uint4 last_b1 = {};
    const __nv_bfloat16* bank_token_base = bank_ptr + token * stride_bank_token;
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(
            bank_token_base + static_cast<int64_t>(r) * stride_bank_row);
        const uint4 u0 = row_u4[v0_idx];
        const uint4 u1 = row_u4[v1_idx];
        if constexpr (NB <= 3) {
            b0[r] = u0;
            b1[r] = u1;
        } else if constexpr (kStageBankInSmem) {
            if (r < NB - 1) {
                s_bank[r * (2 * block_threads) + v0_idx] = u0;
                s_bank[r * (2 * block_threads) + v1_idx] = u1;
            } else {
                last_b0 = u0;
                last_b1 = u1;
            }
        } else if (r < 3) {
            b0[r] = u0;
            b1[r] = u1;
        }

        float ssq = 0.0f;
        float dot = 0.0f;
        accum_ssq_dot(u0, cw0, ssq, dot);
        accum_ssq_dot(u1, cw1, ssq, dot);
        ssq = warp_reduce_sum(ssq);
        dot = warp_reduce_sum(dot);
        if (lane_id == 0) {
            s_ssq[warp_id][r] = ssq;
            s_dot[warp_id][r] = dot;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (ADD_MODE == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("" : "+l"(bank_ptr), "+l"(prefix_ptr), "+l"(add_src_ptr), "+l"(add_src2_ptr), "+l"(idx_ptr), "+l"(valid_ptr) :: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif

    // Load prefix (already produced by the previous layer before allreduce).
    const uint4* pref_u4 = reinterpret_cast<const uint4*>(
        prefix_ptr + token * stride_prefix_token);
    uint4 vp0 = ADD_MODE != 0 ? __ldg(pref_u4 + v0_idx) : pref_u4[v0_idx];
    uint4 vp1 = ADD_MODE != 0 ? __ldg(pref_u4 + v1_idx) : pref_u4[v1_idx];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (ADD_MODE != 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("" : "+l"(bank_ptr), "+l"(prefix_ptr), "+l"(add_src_ptr), "+l"(add_src2_ptr), "+l"(idx_ptr), "+l"(valid_ptr) :: "memory");
        if constexpr (ADD_MODE == 3) {
            add_src2_ptr = pdl_acquire_ptr(add_src2_ptr);
        }
        if constexpr (ADD_MODE == 2) {
            idx_ptr = pdl_acquire_ptr(idx_ptr);
            valid_ptr = pdl_acquire_ptr(valid_ptr);
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif

    vp0 = residual_prefix<ADD_MODE>(
        vp0, v0_idx, token, add_src_ptr, stride_add_src_token, add_src2_ptr,
        stride_add_src2_token, idx_ptr, valid_ptr, prefix_out_ptr,
        stride_prefix_out_token, write_prefix_out);
    vp1 = residual_prefix<ADD_MODE>(
        vp1, v1_idx, token, add_src_ptr, stride_add_src_token, add_src2_ptr,
        stride_add_src2_token, idx_ptr, valid_ptr, prefix_out_ptr,
        stride_prefix_out_token, write_prefix_out);

    // Reduce prefix (row NB).
    {
        float ssq = 0.0f;
        float dot = 0.0f;
        accum_ssq_dot(vp0, cw0, ssq, dot);
        accum_ssq_dot(vp1, cw1, ssq, dot);
        ssq = warp_reduce_sum(ssq);
        dot = warp_reduce_sum(dot);
        if (lane_id == 0) {
            s_ssq[warp_id][NB] = ssq;
            s_dot[warp_id][NB] = dot;
        }
    }

    // Barrier 1: all warps' (ssq, dot) are visible in smem.
    __syncthreads();

    // Every warp independently computes softmax(scores) over rows 0..NB:
    // lane r (< NB + 1) sums across all warps, computes score[r], then a
    // 4-step warp-shuffle reduction produces prob[r] in lane r.
    const float inv_H = 1.0f / static_cast<float>(H);
    float my_score = -FLT_MAX;
    if (lane_id <= NB) {
        float total_ssq = 0.0f;
        float total_dot = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            total_ssq += s_ssq[w][lane_id];
            total_dot += s_dot[w][lane_id];
        }
        const float rrms = rsqrtf(total_ssq * inv_H + res_eps);
        my_score = (rrms == 0.0f) ? 0.0f : (total_dot * rrms);
    }

    const float my_prob = row_softmax<NB>(my_score, lane_id);

    // Mix prefix first, then bank rows in their original order.
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        const float p_last = __shfl_sync(0xffffffffu, my_prob, NB);
        fma_scaled_u4(vp0, p_last, acc0);
        fma_scaled_u4(vp1, p_last, acc1);
    }
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        const float p_r = __shfl_sync(0xffffffffu, my_prob, r);
        if constexpr (NB <= 3) {
            fma_scaled_u4(b0[r], p_r, acc0);
            fma_scaled_u4(b1[r], p_r, acc1);
        } else if constexpr (kStageBankInSmem) {
            if (r < NB - 1) {
                fma_scaled_u4(s_bank[r * (2 * block_threads) + v0_idx], p_r, acc0);
                fma_scaled_u4(s_bank[r * (2 * block_threads) + v1_idx], p_r, acc1);
            } else {
                fma_scaled_u4(last_b0, p_r, acc0);
                fma_scaled_u4(last_b1, p_r, acc1);
            }
        } else if (r < 3) {
            fma_scaled_u4(b0[r], p_r, acc0);
            fma_scaled_u4(b1[r], p_r, acc1);
        } else {
            const auto* row = reinterpret_cast<const uint4*>(
                bank_token_base + static_cast<int64_t>(r) * stride_bank_row);
            fma_scaled_u4(row[v0_idx], p_r, acc0);
            fma_scaled_u4(row[v1_idx], p_r, acc1);
        }
    }

    // Match the unfused path's BF16 boundary between depth-mix and RMSNorm.
    const uint4 acc_u0 = pack_f32_to_u4_bf16(acc0);
    const uint4 acc_u1 = pack_f32_to_u4_bf16(acc1);
    unpack_u4_bf16_to_f32(acc_u0, acc0);
    unpack_u4_bf16_to_f32(acc_u1, acc1);

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss = fmaf(acc0[i], acc0[i], ss);
        ss = fmaf(acc1[i], acc1[i], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane_id == 0) {
        s_norm_ss[warp_id] = ss;
    }

    const uint4* ln_u4 = reinterpret_cast<const uint4*>(ln_w_ptr);
    const uint4 ln_v0 = __ldg(ln_u4 + v0_idx);
    const uint4 ln_v1 = __ldg(ln_u4 + v1_idx);

    // Barrier 2: all warps' RMSNorm sum-of-squares are visible in smem.
    __syncthreads();

    float total_norm_ss = 0.0f;
    for (int w = 0; w < num_warps; ++w) {
        total_norm_ss += s_norm_ss[w];
    }
    const float inv_rms = rsqrtf(total_norm_ss * inv_H + ln_eps);

    // Multiply by inv_rms * ln_w and store two coalesced uint4 vectors.
    float w0[8], w1[8];
    unpack_u4_bf16_to_f32(ln_v0, w0);
    unpack_u4_bf16_to_f32(ln_v1, w1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = acc0[i] * inv_rms * w0[i];
        acc1[i] = acc1[i] * inv_rms * w1[i];
    }

    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr + token * stride_out_token);
    out_u4[v0_idx] = pack_f32_to_u4_bf16(acc0);
    out_u4[v1_idx] = pack_f32_to_u4_bf16(acc1);
}

constexpr int kClusterSize = 4;
constexpr int kClusterThreads = 224;
constexpr int kClusterHidden = kClusterSize * kClusterThreads * 8;

constexpr int kCluster2Size = 2;
constexpr int kCluster2Threads = 448;
constexpr int kCluster2Warps = kCluster2Threads / kWarpSize;
static_assert(kCluster2Size * kCluster2Threads * 8 == kClusterHidden);

template <int NB, int ADD_MODE>
__global__ void __launch_bounds__(896, 1) attn_res_rmsnorm_896t_kernel(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* __restrict__ prefix_out_ptr,
    const __nv_bfloat16* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int H,
    bool write_prefix_out
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int Warps = 28;
    const int tid = threadIdx.x;
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
    const int v_idx = tid;
    const int64_t token = blockIdx.x;
    constexpr float inv_H = 1.0f / kClusterHidden;
    const bool paired_order = gridDim.x > 64;

    __shared__ float s_ssq[Warps][NB + 1], s_dot[Warps][NB + 1];
    __shared__ float s_norm_ss[Warps];
    union PairScratch {
        struct {
            float ssq[NB + 1][448], dot[NB + 1][448];
        } scores;
        uint4 mixed[448];
    };
    __shared__ PairScratch s_pair;
    float cw[8];
    load_cw_8(cw_ptr, v_idx, cw);

    // Whole-row fused attention accumulates the first vector, then the
    // second, before its warp reduction. Pass the unrounded accumulator
    // between halves to retain that order with one cached vector per thread.
    auto score_vector = [&](uint4 value, int row) {
        float ssq = 0.f, dot = 0.f;
        if (!paired_order || tid < 448) {
            accum_ssq_dot(value, cw, ssq, dot);
        }
        if (paired_order) {
            if (tid < 448) {
                s_pair.scores.ssq[row][tid] = ssq;
                s_pair.scores.dot[row][tid] = dot;
                if (lane == 0) {
                    s_ssq[warp][row] = 0.f;
                    s_dot[warp][row] = 0.f;
                }
            }
        } else {
            ssq = warp_reduce_sum(ssq);
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_ssq[warp][row] = ssq;
                s_dot[warp][row] = dot;
            }
        }
    };

    uint4 b[NB];
    const auto* bank_token = bank_ptr + token * stride_bank_token;
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        b[r] = reinterpret_cast<const uint4*>(bank_token + r * stride_bank_row)[v_idx];
        score_vector(b[r], r);
    }

    if constexpr (ADD_MODE == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        prefix_ptr = pdl_acquire_ptr(prefix_ptr);
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }

    const uint4* pref_u4 = reinterpret_cast<const uint4*>(
        prefix_ptr + token * stride_prefix_token);
    uint4 vp = ADD_MODE != 0 ? __ldg(pref_u4 + v_idx) : pref_u4[v_idx];
    if constexpr (ADD_MODE != 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        add_src_ptr = pdl_acquire_ptr(add_src_ptr);
        if constexpr (ADD_MODE == 3) {
            add_src2_ptr = pdl_acquire_ptr(add_src2_ptr);
        }
        if constexpr (ADD_MODE == 2) {
            idx_ptr = pdl_acquire_ptr(idx_ptr);
            valid_ptr = pdl_acquire_ptr(valid_ptr);
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    vp = residual_prefix<ADD_MODE>(
        vp, v_idx, token, add_src_ptr, stride_add_src_token, add_src2_ptr,
        stride_add_src2_token, idx_ptr, valid_ptr, prefix_out_ptr,
        stride_prefix_out_token, write_prefix_out);

    score_vector(vp, NB);
    __syncthreads();
    if (paired_order) {
        if (tid >= 448) {
            auto finish_score = [&](uint4 value, int row) {
                float ssq = s_pair.scores.ssq[row][tid - 448];
                float dot = s_pair.scores.dot[row][tid - 448];
                accum_ssq_dot(value, cw, ssq, dot);
                ssq = warp_reduce_sum(ssq);
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    s_ssq[warp][row] = ssq;
                    s_dot[warp][row] = dot;
                }
            };
            #pragma unroll
            for (int r = 0; r < NB; ++r) finish_score(b[r], r);
            finish_score(vp, NB);
        }
        __syncthreads();
    }

    float score = -FLT_MAX;
    if (lane <= NB) {
        float ss0 = 0.f, ss1 = 0.f, dot0 = 0.f, dot1 = 0.f;
        #pragma unroll
        for (int w = 0; w < 14; ++w) {
            ss0 += s_ssq[w][lane];
            ss1 += s_ssq[w + 14][lane];
            dot0 += s_dot[w][lane];
            dot1 += s_dot[w + 14][lane];
        }
        const float ts = ss0 + ss1, td = dot0 + dot1;
        const float rrms = rsqrtf(ts * inv_H + res_eps);
        score = rrms == 0.f ? 0.f : td * rrms;
    }
    const float prob = row_softmax<NB>(score, lane);
    float acc[8] = {};
    fma_scaled_u4(vp, __shfl_sync(0xffffffffu, prob, NB), acc);
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        fma_scaled_u4(b[r], __shfl_sync(0xffffffffu, prob, r), acc);
    }
    unpack_u4_bf16_to_f32(pack_f32_to_u4_bf16(acc), acc);

    float nss = 0.f;
    if (paired_order) {
        if (tid < 448) s_pair.mixed[tid] = pack_f32_to_u4_bf16(acc);
        __syncthreads();
        if (tid >= 448) {
            float first[8];
            unpack_u4_bf16_to_f32(s_pair.mixed[tid - 448], first);
            // RMSNorm interleaves the two vectors after the BF16 boundary.
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                nss = fmaf(first[i], first[i], nss);
                nss = fmaf(acc[i], acc[i], nss);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            nss = fmaf(acc[i], acc[i], nss);
        }
    }
    nss = warp_reduce_sum(nss);
    if (lane == 0) {
        s_norm_ss[warp] = nss;
    }
    __syncthreads();
    float half0 = 0.f, half1 = 0.f;
    #pragma unroll
    for (int w = 0; w < 14; ++w) {
        half0 += s_norm_ss[w];
        half1 += s_norm_ss[w + 14];
    }
    const float total = half0 + half1;
    const float iln = rsqrtf(total * inv_H + ln_eps);
    float weights[8];
    unpack_u4_bf16_to_f32(__ldg(reinterpret_cast<const uint4*>(ln_w_ptr) + v_idx), weights);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = acc[i] * iln * weights[i];
    }
    auto* out_u4 = reinterpret_cast<uint4*>(out_ptr + token * stride_out_token);
    out_u4[v_idx] = pack_f32_to_u4_bf16(acc);
#elif defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
}

// A receiver's transaction barrier accounts for every incoming store, so
// its shared storage needs no cluster-wide barrier at kernel exit.
__device__ __forceinline__ void cluster_store_sum(
    float* dst, float value, uint64_t* barrier, int peer
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned remote_dst, remote_bar;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(remote_dst) : "r"(addr), "r"(peer));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(remote_bar) : "r"(bar), "r"(peer));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 :: "r"(remote_dst), "r"(__float_as_uint(value)), "r"(remote_bar) : "memory");
#endif
}

__device__ __forceinline__ void cluster_wait_sum(uint64_t* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(ready) : "r"(bar) : "memory");
    } while (!ready);
#endif
}

template <int NB, int ADD_MODE, int ClusterSize, int Warps>
__device__ __forceinline__ void attn_res_rmsnorm_cluster(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* __restrict__ prefix_out_ptr,
    const __nv_bfloat16* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    bool write_prefix_out
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cg::cluster_group cluster = cg::this_cluster();
    const int tid = threadIdx.x;
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
    const int c_rank = cluster.block_rank();
    const int v_idx = c_rank * (Warps * kWarpSize) + tid;
    const int64_t token = static_cast<int64_t>(blockIdx.x) / ClusterSize;
    constexpr float inv_H = 1.0f / kClusterHidden;

    __shared__ float s_ssq[Warps][NB + 1], s_dot[Warps][NB + 1];
    __shared__ float s_cta_ssq[ClusterSize][NB + 1], s_cta_dot[ClusterSize][NB + 1];
    __shared__ float s_norm_ss[Warps], s_cta_norm_ss[ClusterSize];
    __shared__ uint64_t score_full, norm_full;
    if (tid == 0) {
        const unsigned score_bar = static_cast<unsigned>(__cvta_generic_to_shared(&score_full));
        const unsigned norm_bar = static_cast<unsigned>(__cvta_generic_to_shared(&norm_full));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(score_bar) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(norm_bar) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(score_bar), "r"(2 * (NB + 1) * (ClusterSize - 1) * unsigned(sizeof(float))) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(norm_bar), "r"((ClusterSize - 1) * unsigned(sizeof(float))) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    float cw[8];
    load_cw_8(cw_ptr, v_idx, cw);
    uint4 b[NB];
    const auto* bank_token = bank_ptr + token * stride_bank_token;
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        b[r] = reinterpret_cast<const uint4*>(bank_token + r * stride_bank_row)[v_idx];
        float ssq = 0.f, dot = 0.f;
        accum_ssq_dot(b[r], cw, ssq, dot);
        ssq = warp_reduce_sum(ssq);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_ssq[warp][r] = ssq;
            s_dot[warp][r] = dot;
        }
    }

    if constexpr (ADD_MODE == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        prefix_ptr = pdl_acquire_ptr(prefix_ptr);
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }

    const uint4* pref_u4 = reinterpret_cast<const uint4*>(
        prefix_ptr + token * stride_prefix_token);
    uint4 vp = ADD_MODE != 0 ? __ldg(pref_u4 + v_idx) : pref_u4[v_idx];
    if constexpr (ADD_MODE != 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        add_src_ptr = pdl_acquire_ptr(add_src_ptr);
        if constexpr (ADD_MODE == 3) {
            add_src2_ptr = pdl_acquire_ptr(add_src2_ptr);
        }
        if constexpr (ADD_MODE == 2) {
            idx_ptr = pdl_acquire_ptr(idx_ptr);
            valid_ptr = pdl_acquire_ptr(valid_ptr);
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    vp = residual_prefix<ADD_MODE>(
        vp, v_idx, token, add_src_ptr, stride_add_src_token, add_src2_ptr,
        stride_add_src2_token, idx_ptr, valid_ptr, prefix_out_ptr,
        stride_prefix_out_token, write_prefix_out);

    float ssq = 0.f, dot = 0.f;
    accum_ssq_dot(vp, cw, ssq, dot);
    ssq = warp_reduce_sum(ssq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        s_ssq[warp][NB] = ssq;
        s_dot[warp][NB] = dot;
    }
    __syncthreads();

    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid <= NB) {
        float ts = 0.f, td = 0.f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            ts += s_ssq[w][tid];
            td += s_dot[w][tid];
        }
        s_cta_ssq[c_rank][tid] = ts;
        s_cta_dot[c_rank][tid] = td;
        #pragma unroll
        for (int peer = 0; peer < ClusterSize; ++peer) {
            if (peer != c_rank) {
                cluster_store_sum(&s_cta_ssq[c_rank][tid], ts, &score_full, peer);
                cluster_store_sum(&s_cta_dot[c_rank][tid], td, &score_full, peer);
            }
        }
    }
    __syncthreads();
    cluster_wait_sum(&score_full);

    float score = -FLT_MAX;
    if (lane <= NB) {
        float ts = 0.f, td = 0.f;
        if constexpr (ClusterSize == 2) {
            ts = s_cta_ssq[0][lane] + s_cta_ssq[1][lane];
            td = s_cta_dot[0][lane] + s_cta_dot[1][lane];
        } else {
            #pragma unroll
            for (int cr = 0; cr < ClusterSize; ++cr) {
                ts += s_cta_ssq[cr][lane];
                td += s_cta_dot[cr][lane];
            }
        }
        const float rrms = rsqrtf(ts * inv_H + res_eps);
        score = rrms == 0.f ? 0.f : td * rrms;
    }
    const float prob = row_softmax<NB>(score, lane);
    float acc[8] = {};
    fma_scaled_u4(vp, __shfl_sync(0xffffffffu, prob, NB), acc);
    #pragma unroll
    for (int r = 0; r < NB; ++r) {
        fma_scaled_u4(b[r], __shfl_sync(0xffffffffu, prob, r), acc);
    }
    unpack_u4_bf16_to_f32(pack_f32_to_u4_bf16(acc), acc);

    float nss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nss = fmaf(acc[i], acc[i], nss);
    }
    nss = warp_reduce_sum(nss);
    if (lane == 0) {
        s_norm_ss[warp] = nss;
    }
    __syncthreads();
    const uint4 ln_v = __ldg(reinterpret_cast<const uint4*>(ln_w_ptr) + v_idx);
    if (tid < ClusterSize) {
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            sum += s_norm_ss[w];
        }
        if (tid == c_rank) {
            s_cta_norm_ss[c_rank] = sum;
        } else {
            cluster_store_sum(&s_cta_norm_ss[c_rank], sum, &norm_full, tid);
        }
    }
    __syncthreads();
    cluster_wait_sum(&norm_full);

    float total = 0.f;
    if constexpr (ClusterSize == 2) {
        total = s_cta_norm_ss[0] + s_cta_norm_ss[1];
    } else {
        #pragma unroll
        for (int cr = 0; cr < ClusterSize; ++cr) {
            total += s_cta_norm_ss[cr];
        }
    }
    const float iln = rsqrtf(total * inv_H + ln_eps);
    float weights[8];
    unpack_u4_bf16_to_f32(ln_v, weights);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = acc[i] * iln * weights[i];
    }
    auto* out_u4 = reinterpret_cast<uint4*>(out_ptr + token * stride_out_token);
    out_u4[v_idx] = pack_f32_to_u4_bf16(acc);
#elif defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
}

template <int NB, int ADD_MODE>
__global__ void
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__cluster_dims__(4, 1, 1)
#endif
__launch_bounds__(224, 2) attn_res_rmsnorm_cluster4_kernel(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* __restrict__ prefix_out_ptr,
    const __nv_bfloat16* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int H,
    bool write_prefix_out
) {
    attn_res_rmsnorm_cluster<NB, ADD_MODE, kClusterSize, kClusterThreads / kWarpSize>(
        prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr, prefix_out_ptr,
        bank_ptr, cw_ptr, ln_w_ptr, out_ptr, res_eps, ln_eps, stride_prefix_token,
        stride_add_src_token, stride_add_src2_token, stride_prefix_out_token,
        stride_bank_token, stride_bank_row, stride_out_token, write_prefix_out);
}

template <int NB, int ADD_MODE>
__global__ void
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__cluster_dims__(2, 1, 1)
#endif
__launch_bounds__(448, 1) attn_res_rmsnorm_cluster2_448t_kernel(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* __restrict__ prefix_out_ptr,
    const __nv_bfloat16* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int H,
    bool write_prefix_out
) {
    attn_res_rmsnorm_cluster<NB, ADD_MODE, kCluster2Size, kCluster2Warps>(
        prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr, prefix_out_ptr,
        bank_ptr, cw_ptr, ln_w_ptr, out_ptr, res_eps, ln_eps, stride_prefix_token,
        stride_add_src_token, stride_add_src2_token, stride_prefix_out_token,
        stride_bank_token, stride_bank_row, stride_out_token, write_prefix_out);
}

// Cache setup by device and concrete kernel; never accept compiler spills.
// Attribute changes happen only when a larger dynamic allocation is first used.
template <typename Kernel>
void prepare_attn_res_kernel(Kernel kernel, size_t smem_bytes) {
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, size_t> configured;
    int device;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    const auto key = std::make_pair(device, reinterpret_cast<const void*>(kernel));
    std::lock_guard<std::mutex> lock(mutex);
    auto found = configured.find(key);
    if (found != configured.end() && found->second >= smem_bytes) return;
    cudaFuncAttributes attrs{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
    TORCH_CHECK(attrs.localSizeBytes == 0,
                "attention residual RMSNorm requires zero local-memory usage");
    if (smem_bytes > 0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    configured[key] = smem_bytes;
}

template <int NB, int ADD_MODE>
void launch_attn_res_rmsnorm_impl(
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* prefix_out_ptr,
    const __nv_bfloat16* bank_ptr,
    const float* cw_ptr,
    const __nv_bfloat16* ln_w_ptr,
    __nv_bfloat16* out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int num_tokens,
    int H,
    bool write_prefix_out,
    bool enable_pdl,
    cudaStream_t stream
) {
    // PDL is enabled exactly on SM90+, where static clusters are supported.
    auto kernel = H <= 7168 ? attn_res_rmsnorm_kernel<NB, ADD_MODE, 448>
                            : attn_res_rmsnorm_kernel<NB, ADD_MODE, 512>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_tokens);
    cfg.blockDim = dim3(H / 16);
    cfg.stream = stream;
    if (enable_pdl && H == kClusterHidden) {
        if (num_tokens <= 64) {
            kernel = attn_res_rmsnorm_cluster4_kernel<NB, ADD_MODE>;
            cfg.gridDim = dim3(num_tokens * kClusterSize);
            cfg.blockDim = dim3(kClusterThreads);
        } else if (num_tokens <= 72) {
            kernel = attn_res_rmsnorm_cluster2_448t_kernel<NB, ADD_MODE>;
            cfg.gridDim = dim3(num_tokens * kCluster2Size);
            cfg.blockDim = dim3(kCluster2Threads);
        }
    }
    const bool single_cta = cfg.blockDim.x == static_cast<unsigned>(H / 16)
        && cfg.gridDim.x == static_cast<unsigned>(num_tokens);
    if constexpr (NB >= 4) {
        if (single_cta) {
            int device;
            C10_CUDA_CHECK(cudaGetDevice(&device));
            // Runtime properties are cached by the CUDA context layer.
            const auto* props = at::cuda::getDeviceProperties(device);
            const size_t smem_bytes = (NB >= 4) ? size_t(NB - 1) * H * sizeof(__nv_bfloat16)
                                                 : size_t(NB) * H * sizeof(__nv_bfloat16);
            if (num_tokens > props->multiProcessorCount
                && smem_bytes <= props->sharedMemPerBlockOptin) {
                kernel = H <= 7168 ? attn_res_rmsnorm_kernel<NB, ADD_MODE, 448, true>
                                  : attn_res_rmsnorm_kernel<NB, ADD_MODE, 512, true>;
                cfg.dynamicSmemBytes = smem_bytes;
            }
        }
    }
    prepare_attn_res_kernel(kernel, cfg.dynamicSmemBytes);
    cudaLaunchAttribute attr = {};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, kernel, prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,
        prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr, res_eps, ln_eps,
        stride_prefix_token, stride_add_src_token, stride_add_src2_token,
        stride_prefix_out_token, stride_bank_token, stride_bank_row,
        stride_out_token, H, write_prefix_out));
}

template <int ADD_MODE>
void dispatch_nb(
    int nb,
    const __nv_bfloat16* prefix_ptr,
    const __nv_bfloat16* add_src_ptr,
    const __nv_bfloat16* add_src2_ptr,
    const int64_t* idx_ptr,
    const int32_t* valid_ptr,
    __nv_bfloat16* prefix_out_ptr,
    const __nv_bfloat16* bank_ptr,
    const float* cw_ptr,
    const __nv_bfloat16* ln_w_ptr,
    __nv_bfloat16* out_ptr,
    float res_eps,
    float ln_eps,
    int64_t stride_prefix_token,
    int64_t stride_add_src_token,
    int64_t stride_add_src2_token,
    int64_t stride_prefix_out_token,
    int64_t stride_bank_token,
    int64_t stride_bank_row,
    int64_t stride_out_token,
    int num_tokens,
    int H,
    bool write_prefix_out,
    bool enable_pdl,
    cudaStream_t stream
) {
#define AR_CASE(N)                                                            \
    case N:                                                                   \
        launch_attn_res_rmsnorm_impl<N, ADD_MODE>(                            \
            prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,        \
            prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr,              \
            res_eps, ln_eps,                                                  \
            stride_prefix_token, stride_add_src_token, stride_add_src2_token, \
            stride_prefix_out_token, stride_bank_token, stride_bank_row,      \
            stride_out_token, num_tokens, H, write_prefix_out, enable_pdl,    \
            stream);                                                          \
        break
    switch (nb) {
        AR_CASE(1);
        AR_CASE(2);
        AR_CASE(3);
        AR_CASE(4);
        AR_CASE(5);
        AR_CASE(6);
        AR_CASE(7);
        AR_CASE(8);
        default:
            TORCH_CHECK(false, "attn_res_rmsnorm_cuda: unsupported num_bank_rows=", nb,
                        " (expected 1..", kMaxBankRows, ")");
    }
#undef AR_CASE
}

inline bool is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

void attn_res_rmsnorm_cuda(
    torch::Tensor prefix_sum,
    torch::Tensor bank,
    torch::Tensor cw,
    torch::Tensor ln_w,
    torch::Tensor out,
    double res_eps,
    double ln_eps,
    int64_t add_mode,
    c10::optional<torch::Tensor> add_src,
    c10::optional<torch::Tensor> add_src2,
    c10::optional<torch::Tensor> idx,
    c10::optional<torch::Tensor> valid,
    c10::optional<torch::Tensor> prefix_out,
    bool write_prefix_out
) {
    TORCH_CHECK(prefix_sum.is_cuda() && prefix_sum.dtype() == torch::kBFloat16,
                "prefix_sum must be CUDA BF16");
    TORCH_CHECK(prefix_sum.dim() == 2 && prefix_sum.stride(1) == 1,
                "prefix_sum must be 2D with inner stride 1");
    TORCH_CHECK(bank.is_cuda() && bank.dtype() == torch::kBFloat16 && bank.dim() == 3 && bank.stride(2) == 1,
                "bank must be 3D CUDA BF16 with inner stride 1");
    TORCH_CHECK(cw.is_cuda() && cw.dtype() == torch::kFloat32 && cw.dim() == 1 && cw.is_contiguous(),
                "cw must be 1D contiguous CUDA FP32");
    TORCH_CHECK(ln_w.is_cuda() && ln_w.dtype() == torch::kBFloat16 && ln_w.dim() == 1 && ln_w.is_contiguous(),
                "ln_w must be 1D contiguous CUDA BF16");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1,
                "out must be 2D CUDA BF16 with inner stride 1");

    const int64_t num_tokens = prefix_sum.size(0);
    const int64_t H = prefix_sum.size(1);
    const int64_t nb = bank.size(1);
    TORCH_CHECK(H >= 512 && H <= 8192 && (H % 512) == 0,
                "attn_res_rmsnorm_cuda requires H in [512, 8192] multiple of 512, got ", H);
    TORCH_CHECK(nb >= 1 && nb <= kMaxBankRows,
                "attn_res_rmsnorm_cuda requires 1 <= nb <= 8, got ", nb);
    TORCH_CHECK(bank.size(0) == num_tokens && bank.size(2) == H, "bank shape mismatch");
    TORCH_CHECK(cw.size(0) == H && ln_w.size(0) == H, "weight length mismatch");
    TORCH_CHECK(out.size(0) == num_tokens && out.size(1) == H, "out shape mismatch");
    TORCH_CHECK(add_mode >= 0 && add_mode <= 3, "invalid add_mode=", add_mode);

    if (num_tokens == 0) {
        return;
    }

    const auto* prefix_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix_sum.data_ptr());
    const auto* bank_ptr = reinterpret_cast<const __nv_bfloat16*>(bank.data_ptr());
    const float* cw_ptr = cw.data_ptr<float>();
    const auto* ln_w_ptr = reinterpret_cast<const __nv_bfloat16*>(ln_w.data_ptr());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    TORCH_CHECK(is_16b_aligned(prefix_ptr) && is_16b_aligned(bank_ptr) &&
                is_16b_aligned(cw_ptr) && is_16b_aligned(ln_w_ptr) &&
                is_16b_aligned(out_ptr),
                "attn_res_rmsnorm_cuda requires 16-byte aligned pointers");
    TORCH_CHECK((prefix_sum.stride(0) % 8) == 0 && (bank.stride(0) % 8) == 0 &&
                (bank.stride(1) % 8) == 0 && (out.stride(0) % 8) == 0,
                "attn_res_rmsnorm_cuda requires 8-element aligned row strides");

    const __nv_bfloat16* add_src_ptr = nullptr;
    int64_t stride_add_src = 0;
    if (add_mode >= 1) {
        TORCH_CHECK(add_src.has_value(), "add_src required for add_mode=", add_mode);
        const auto& t = *add_src;
        TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kBFloat16 && t.dim() == 2 &&
                    t.stride(1) == 1 && t.size(1) == H && (t.stride(0) % 8) == 0,
                    "add_src invalid layout");
        if (add_mode == 1 || add_mode == 3) {
            TORCH_CHECK(t.size(0) == num_tokens, "add_src rows mismatch");
        }
        add_src_ptr = reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
        TORCH_CHECK(is_16b_aligned(add_src_ptr), "add_src must be 16-byte aligned");
        stride_add_src = t.stride(0);
    }

    const __nv_bfloat16* add_src2_ptr = nullptr;
    int64_t stride_add_src2 = 0;
    if (add_mode == 3) {
        TORCH_CHECK(add_src2.has_value(), "add_src2 required for add_mode=3");
        const auto& t = *add_src2;
        TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kBFloat16 && t.dim() == 2 &&
                    t.stride(1) == 1 && t.size(0) == num_tokens && t.size(1) == H &&
                    (t.stride(0) % 8) == 0,
                    "add_src2 invalid layout");
        add_src2_ptr = reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
        TORCH_CHECK(is_16b_aligned(add_src2_ptr), "add_src2 must be 16-byte aligned");
        stride_add_src2 = t.stride(0);
    }

    const int64_t* idx_ptr = nullptr;
    const int32_t* valid_ptr = nullptr;
    if (add_mode == 2) {
        TORCH_CHECK(idx.has_value() && valid.has_value(), "idx and valid required for add_mode=2");
        TORCH_CHECK(idx->is_cuda() && idx->dtype() == torch::kInt64 && idx->is_contiguous() && idx->numel() == num_tokens,
                    "idx must be contiguous int64 [T]");
        TORCH_CHECK(valid->is_cuda() && valid->dtype() == torch::kInt32 && valid->is_contiguous() && valid->numel() == num_tokens,
                    "valid must be contiguous int32 [T]");
        idx_ptr = idx->data_ptr<int64_t>();
        valid_ptr = valid->data_ptr<int32_t>();
    }

    __nv_bfloat16* prefix_out_ptr = nullptr;
    int64_t stride_prefix_out = 0;
    if (write_prefix_out && add_mode >= 1) {
        TORCH_CHECK(prefix_out.has_value(), "prefix_out required when write_prefix_out=true");
        const auto& t = *prefix_out;
        TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kBFloat16 && t.dim() == 2 &&
                    t.stride(1) == 1 && t.size(0) == num_tokens && t.size(1) == H &&
                    (t.stride(0) % 8) == 0,
                    "prefix_out invalid layout");
        prefix_out_ptr = reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
        TORCH_CHECK(is_16b_aligned(prefix_out_ptr), "prefix_out must be 16-byte aligned");
        stride_prefix_out = t.stride(0);
    }

    const c10::cuda::CUDAGuard guard(prefix_sum.device());
    const int dev = prefix_sum.get_device();
    int cc_major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    const bool enable_pdl = (cc_major >= 9);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev);

    switch (add_mode) {
        case 0:
            dispatch_nb<0>(
                static_cast<int>(nb), prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,
                prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr,
                static_cast<float>(res_eps), static_cast<float>(ln_eps),
                prefix_sum.stride(0), stride_add_src, stride_add_src2, stride_prefix_out,
                bank.stride(0), bank.stride(1), out.stride(0),
                static_cast<int>(num_tokens), static_cast<int>(H), false, enable_pdl, stream);
            break;
        case 1:
            dispatch_nb<1>(
                static_cast<int>(nb), prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,
                prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr,
                static_cast<float>(res_eps), static_cast<float>(ln_eps),
                prefix_sum.stride(0), stride_add_src, stride_add_src2, stride_prefix_out,
                bank.stride(0), bank.stride(1), out.stride(0),
                static_cast<int>(num_tokens), static_cast<int>(H), write_prefix_out, enable_pdl, stream);
            break;
        case 2:
            dispatch_nb<2>(
                static_cast<int>(nb), prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,
                prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr,
                static_cast<float>(res_eps), static_cast<float>(ln_eps),
                prefix_sum.stride(0), stride_add_src, stride_add_src2, stride_prefix_out,
                bank.stride(0), bank.stride(1), out.stride(0),
                static_cast<int>(num_tokens), static_cast<int>(H), write_prefix_out, enable_pdl, stream);
            break;
        case 3:
            dispatch_nb<3>(
                static_cast<int>(nb), prefix_ptr, add_src_ptr, add_src2_ptr, idx_ptr, valid_ptr,
                prefix_out_ptr, bank_ptr, cw_ptr, ln_w_ptr, out_ptr,
                static_cast<float>(res_eps), static_cast<float>(ln_eps),
                prefix_sum.stride(0), stride_add_src, stride_add_src2, stride_prefix_out,
                bank.stride(0), bank.stride(1), out.stride(0),
                static_cast<int>(num_tokens), static_cast<int>(H), write_prefix_out, enable_pdl, stream);
            break;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attn_res_rmsnorm", &attn_res_rmsnorm_cuda,
          "Single-pass multi-warp Block-Attention-Residual + RMSNorm (CUDA, PDL)",
          py::arg("prefix_sum"),
          py::arg("bank"),
          py::arg("cw"),
          py::arg("ln_w"),
          py::arg("out"),
          py::arg("res_eps"),
          py::arg("ln_eps"),
          py::arg("add_mode") = 0,
          py::arg("add_src") = c10::nullopt,
          py::arg("add_src2") = c10::nullopt,
          py::arg("idx") = c10::nullopt,
          py::arg("valid") = c10::nullopt,
          py::arg("prefix_out") = c10::nullopt,
          py::arg("write_prefix_out") = false);
}
