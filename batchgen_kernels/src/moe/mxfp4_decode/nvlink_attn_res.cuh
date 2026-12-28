// NVLS collectives followed by Block Attention Residuals and RMSNorm.
#pragma once
#include "nvlink.cuh"
#include <cfloat>

namespace mxfp4_decode {
namespace {

struct AttnResConfig {
    int splits, threads, grid;
    AttnResConfig(int tokens, int vecs, int nb, int grid_cap) {
        const int target = tokens <= 16 ? 4 :
            (tokens <= 32 || (tokens <= 64 && nb >= 4)) ? 2 : 1;
        splits = std::max(1, std::min({target, grid_cap / tokens, vecs}));
        const int vectors = splits == 1 ? 2 : 1;
        const int slice = (vecs + splits - 1) / splits;
        threads = ((slice + vectors * 32 - 1) / (vectors * 32)) * 32;
        grid = std::min(tokens * splits, grid_cap);
    }
};

struct AttnResParams {
    const __nv_bfloat16 *input, *addend, *prefix, *bank, *weight;
    const float* cw;
    __nv_bfloat16 *out, *prefix_out;
    int64_t bank_stride_tok, bank_stride_row, prefix_stride_tok, prefix_out_stride_tok;
    int tokens, hidden, splits;
    float res_eps, norm_eps;
};

__device__ __forceinline__ float attn_warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ uint4 attn_add(uint4 lhs, uint4 rhs) {
    return pack_bf16_vector(add_vector(unpack_bf16_vector(lhs), unpack_bf16_vector(rhs)));
}

struct AttnFloat8 { float v[8]; };

__device__ __forceinline__ AttnFloat8 attn_unpack(uint4 value) {
    const Float8 f = unpack_bf16_vector(value);
    return {{f.v0.x, f.v0.y, f.v1.x, f.v1.y, f.v2.x, f.v2.y, f.v3.x, f.v3.y}};
}

__device__ __forceinline__ uint4 attn_pack(AttnFloat8 f) {
    return pack_bf16_vector({{f.v[0], f.v[1]}, {f.v[2], f.v[3]},
                             {f.v[4], f.v[5]}, {f.v[6], f.v[7]}});
}

__device__ __forceinline__ void attn_accum(uint4 value, const float cw[8], float& ss, float& dot) {
    const AttnFloat8 f = attn_unpack(value);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ss = fmaf(f.v[j], f.v[j], ss);
        dot = fmaf(f.v[j], cw[j], dot);
    }
}

__device__ __forceinline__ void attn_mix(uint4 value, float prob, AttnFloat8& acc) {
    const AttnFloat8 f = attn_unpack(value);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc.v[j] = fmaf(prob, f.v[j], acc.v[j]);
}

__device__ __forceinline__ uint4 attn_load_bank(const __nv_bfloat16* ptr) {
    // Do not let common-subexpression elimination retain the entire bank
    // between the score and mix passes. Bank rows are validated as aligned.
    uint4 value;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(ptr) : "memory");
    return value;
}

// One CTA owns a complete row. Bank rows are streamed via L1-cached loads so
// sum_peers and the four-by-seven warp tree stay within 72 registers/thread.
template <int NB>
__global__ __launch_bounds__(896, 1) void nvls_attn_res_rmsnorm_1cta(
        const __grid_constant__ NvlsWorkspace ws,
        const __grid_constant__ GatherWorkspace ag,
        const __grid_constant__ AttnResParams args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert(NB >= 1 && NB <= 8);
    constexpr int Warps = 28, Vecs = 896;
    constexpr float inv_h = 1.f / 7168;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int v_idx = tid, row = blockIdx.x;
    const bool valid_row = row < args.tokens;
    __shared__ float s_ssq[Warps][NB + 1], s_dot[Warps][NB + 1];
    __shared__ float s_norm_ss[Warps];

    auto load_cw = [&]() {
        struct Cw8 { float v[8]; };
        const auto* cw4 = reinterpret_cast<const float4*>(args.cw + v_idx * 8);
        const float4 a = __ldg(cw4), d = __ldg(cw4 + 1);
        return Cw8{{a.x, a.y, a.z, a.w, d.x, d.y, d.z, d.w}};
    };

    // Weights and active bank rows precede the attention producer. Only its
    // partial and the running prefix require the grid dependency wait.
    if (valid_row) {
        const auto cw = load_cw();
        #pragma unroll
        for (int r = 0; r < NB; ++r) {
            const uint4 bank_val = attn_load_bank(
                args.bank + row * args.bank_stride_tok +
                r * args.bank_stride_row + v_idx * 8);
            float ss = 0.f, dot = 0.f;
            attn_accum(bank_val, cw.v, ss, dot);
            ss = attn_warp_sum(ss);
            dot = attn_warp_sum(dot);
            if (lane == 0) {
                s_ssq[warp][r] = ss;
                s_dot[warp][r] = dot;
            }
        }
    }
    cudaGridDependencySynchronize();
    auto& ctr = ws.control().ar1;
    const uint32_t phase = load_phase(ctr);
    const int slot = phase & 1, count = args.tokens * Vecs;
    if (valid_row) {
        const auto* partial = pdl_acquire_ptr(args.input);
        auto* mc = ws.ar1.at<uint4>(ws.mc, slot) + ws.rank * count + row * Vecs;
        multicast_store(mc + v_idx, sanitize_vector(
            load_bf16_vector(partial + (size_t(row) * Vecs + v_idx) * 8)));
    }
    // This unconditional point also covers an empty or surplus CTA.
    cudaTriggerProgrammaticLaunchCompletion();
    if (valid_row) {
        uint4 cur = sum_peers<true>(
            ws.ar1.at<uint4>(ws.local, slot) + row * Vecs + v_idx, count, ws.timeout_ns);
        const auto* prefix = pdl_acquire_ptr(args.prefix);
        if (prefix)
            cur = attn_add(load_bf16_vector(prefix + row * args.prefix_stride_tok + v_idx * 8), cur);
        if (args.prefix_out)
            store_bf16_vector(args.prefix_out + row * args.prefix_out_stride_tok + v_idx * 8, cur);
        {
            const auto cw = load_cw();
            float ss = 0.f, dot = 0.f;
            attn_accum(cur, cw.v, ss, dot);
            ss = attn_warp_sum(ss);
            dot = attn_warp_sum(dot);
            if (lane == 0) {
                s_ssq[warp][NB] = ss;
                s_dot[warp][NB] = dot;
            }
        }
        __syncthreads();
        float score = -FLT_MAX;
        if (lane <= NB) {
            float ts = 0.f, td = 0.f;
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                float cs = 0.f, cd = 0.f;
                #pragma unroll
                for (int w = 0; w < 7; ++w) {
                    cs += s_ssq[c * 7 + w][lane];
                    cd += s_dot[c * 7 + w][lane];
                }
                ts += cs;
                td += cd;
            }
            const float rrms = rsqrtf(ts * inv_h + args.res_eps);
            score = rrms == 0.f ? 0.f : td * rrms;
        }
        float maximum = score;
        #pragma unroll
        for (int offset = 8; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        const float exponential = lane <= NB ? expf(score - maximum) : 0.f;
        float denominator = exponential;
        #pragma unroll
        for (int offset = 8; offset; offset >>= 1)
            denominator += __shfl_xor_sync(0xffffffffu, denominator, offset);
        const float prob = lane <= NB ? exponential / denominator : 0.f;
        AttnFloat8 mixed{};
        attn_mix(cur, __shfl_sync(0xffffffffu, prob, NB), mixed);
        #pragma unroll
        for (int r = 0; r < NB; ++r) {
            const uint4 bank_val = attn_load_bank(
                args.bank + row * args.bank_stride_tok +
                r * args.bank_stride_row + v_idx * 8);
            attn_mix(bank_val, __shfl_sync(0xffffffffu, prob, r), mixed);
        }
        mixed = attn_unpack(attn_pack(mixed));
        float norm_ss = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) norm_ss = fmaf(mixed.v[j], mixed.v[j], norm_ss);
        norm_ss = attn_warp_sum(norm_ss);
        if (lane == 0) s_norm_ss[warp] = norm_ss;
        __syncthreads();
        float total = 0.f;
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < 7; ++w) sum += s_norm_ss[c * 7 + w];
            total += sum;
        }
        const float inv = rsqrtf(total * inv_h + args.norm_eps);
        const AttnFloat8 weight = attn_unpack(load_bf16_vector(args.weight + v_idx * 8));
        #pragma unroll
        for (int j = 0; j < 8; ++j) mixed.v[j] = mixed.v[j] * inv * weight.v[j];
        store_bf16_vector(args.out + (size_t(row) * Vecs + v_idx) * 8, attn_pack(mixed));
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}


// Vectors=1 for split rows, Vectors=2 for a whole row. Only the collective
// result stays live across reductions; bank rows are streamed twice. Local tagged
// packets join resident CTAs without cluster launch or cooperative scheduling.
template <int NB, int Vectors, bool Gather, bool TwoShot>
__global__ __launch_bounds__(448, 1) void nvls_attn_res_rmsnorm(
        const __grid_constant__ NvlsWorkspace ws,
        const __grid_constant__ GatherWorkspace ag,
        const __grid_constant__ AttnResParams args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto& ctr = Gather ? ag.counter() : TwoShot ? ws.control().ar2 : ws.control().ar1;
    uint32_t phase = load_phase(ctr);
    cudaGridDependencySynchronize();
    phase = load_phase(ctr);
    const auto* input = pdl_acquire_ptr(args.input);
    const auto* addend = pdl_acquire_ptr(args.addend);
    const auto* prefix = pdl_acquire_ptr(args.prefix);
    const auto* bank = pdl_acquire_ptr(args.bank);
    const auto* cw_ptr = pdl_acquire_ptr(args.cw);
    const auto* weight = pdl_acquire_ptr(args.weight);
    const int slot = phase & 1, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int vecs = args.hidden / 8, count = args.tokens * vecs;
    const int local_vecs = vecs / kPeers;
    __shared__ float warp_sums[14][2 * (NB + 1)];
    __shared__ float totals[2 * (NB + 1)];
    __shared__ float norm_warps[14], norm_inv;
    bool pdl_triggered = false;
    if constexpr (TwoShot) {
        // Every CTA participates in the flat collective before changing to
        // row ownership. Per-CTA peer barriers alone cannot order row readers
        // against the other local CTAs' multicast writes.
        auto* in = ws.ar_in.at<uint4>(ws.local, slot);
        auto* mc_in = ws.ar_in.at<uint4>(ws.mc, slot);
        auto* mc_out = ws.ar_out.at<uint4>(ws.mc, slot);
        for (int peer = 0; peer < kPeers; ++peer)
            visit_ar_subchunk(count, peer, [&](int i) { in[i] = load_bf16_vector(input + i * 8); });
        mc_barrier_rel_acq(ws, ws.semaphores().ar_ready[blockIdx.x]);
        visit_ar_subchunk(count, ws.rank, [&](int i) { multicast_store(mc_out + i, multicast_sum(mc_in + i)); });
        mc_barrier_rel_acq(ws, ws.semaphores().ar_done[blockIdx.x]);
        if (tid == 0) publish_fin_partial(&ws.control().attn_ar_ready[blockIdx.x], phase, 0.f);
        for (int cta = tid; cta < gridDim.x; cta += blockDim.x)
            wait_fin_partial(&ws.control().attn_ar_ready[cta], phase, ws.timeout_ns);
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
        pdl_triggered = true;
    }
    const int split = blockIdx.x % args.splits;
    for (int row = blockIdx.x / args.splits; row < args.tokens; row += gridDim.x / args.splits) {
        const int begin = vecs * split / args.splits;
        const int end = vecs * (split + 1) / args.splits;
        if constexpr (Gather) {
            // Send this split's entire local slice before waiting for any peer.
            for (int col = local_vecs * split / args.splits + tid;
                 col < local_vecs * (split + 1) / args.splits; col += blockDim.x)
                multicast_store(ag.slice(ag.mc, slot, row, ag.rank) + col,
                    sanitize_vector(load_bf16_vector(input + (size_t(row) * local_vecs + col) * 8)));
        } else if constexpr (!TwoShot) {
            auto* mc = ws.ar1.at<uint4>(ws.mc, slot) + ws.rank * count + row * vecs;
            for (int i = begin + tid; i < end; i += blockDim.x)
                multicast_store(mc + i, sanitize_vector(load_bf16_vector(input + (size_t(row) * vecs + i) * 8)));
        }
        if constexpr (!TwoShot) {
            if (!pdl_triggered) {
                cudaTriggerProgrammaticLaunchCompletion();
                pdl_triggered = true;
            }
        }
        uint4 cur[Vectors];
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            const int i = begin + tid + v * blockDim.x;
            uint4 reduced = make_uint4(0, 0, 0, 0);
            if (i < end) {
                if constexpr (Gather) {
                    reduced = wait_bf16_vector<true>(
                        ag.slice(ag.peers[ag.rank], slot, row, i / local_vecs) + i % local_vecs,
                        ag.timeout_ns);
                    reduced = attn_add(reduced, load_bf16_vector(addend + (size_t(row) * vecs + i) * 8));
                } else if constexpr (TwoShot) {
                    reduced = ws.ar_out.at<uint4>(ws.local, slot)[row * vecs + i];
                } else {
                    reduced = sum_peers<true>(ws.ar1.at<uint4>(ws.local, slot) + row * vecs + i,
                                              count, ws.timeout_ns);
                }
                // Both additions round separately, as in standalone BF16 ops.
                if (prefix) reduced = attn_add(load_bf16_vector(prefix + row * args.prefix_stride_tok + i * 8), reduced);
                if (args.prefix_out) store_bf16_vector(args.prefix_out + row * args.prefix_out_stride_tok + i * 8, reduced);
            }
            cur[v] = reduced;
        }
        #pragma unroll
        for (int r = 0; r <= NB; ++r) {
            float ss = 0.f, dot = 0.f;
            #pragma unroll
            for (int v = 0; v < Vectors; ++v) {
                const int i = begin + tid + v * blockDim.x;
                float cw[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) cw[j] = i < end ? cw_ptr[i * 8 + j] : 0.f;
                const uint4 value = r == NB ? cur[v] : i < end
                    ? attn_load_bank(bank + row * args.bank_stride_tok + r * args.bank_stride_row + i * 8)
                    : make_uint4(0, 0, 0, 0);
                attn_accum(value, cw, ss, dot);
            }
            ss = attn_warp_sum(ss);
            dot = attn_warp_sum(dot);
            if (lane == 0) {
                warp_sums[warp][2 * r] = ss;
                warp_sums[warp][2 * r + 1] = dot;
            }
        }
        __syncthreads();
        constexpr int part_bank = Gather ? 2 : TwoShot ? 1 : 0;
        if (tid < 2 * (NB + 1)) {
            float sum = 0.f;
            for (int w = 0; w < blockDim.x / 32; ++w) sum += warp_sums[w][tid];
            if (args.splits > 1)
                publish_fin_partial(&ws.control().attn_part[part_bank][row][split][tid], phase, sum);
            else totals[tid] = sum;
        }
        if (args.splits > 1 && tid < 2 * (NB + 1)) {
            float sum = 0.f;
            for (int s = 0; s < args.splits; ++s)
                sum += wait_fin_partial(&ws.control().attn_part[part_bank][row][s][tid], phase, ws.timeout_ns);
            totals[tid] = sum;
        }
        __syncthreads();
        const float inv_h = 1.f / args.hidden;
        float score = -FLT_MAX;
        if (lane <= NB) {
            const float rrms = rsqrtf(totals[2 * lane] * inv_h + args.res_eps);
            score = rrms == 0.f ? 0.f : totals[2 * lane + 1] * rrms;
        }
        float maximum = score;
        #pragma unroll
        for (int offset = 8; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        const float exponential = lane <= NB ? expf(score - maximum) : 0.f;
        float denominator = exponential;
        #pragma unroll
        for (int offset = 8; offset; offset >>= 1)
            denominator += __shfl_xor_sync(0xffffffffu, denominator, offset);
        const float prob = lane <= NB ? exponential / denominator : 0.f;
        AttnFloat8 mixed[Vectors]{};
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            const int i = begin + tid + v * blockDim.x;
            attn_mix(cur[v], __shfl_sync(0xffffffffu, prob, NB), mixed[v]);
            #pragma unroll
            for (int r = 0; r < NB; ++r) {
                const uint4 value = i < end
                    ? attn_load_bank(bank + row * args.bank_stride_tok + r * args.bank_stride_row + i * 8)
                    : make_uint4(0, 0, 0, 0);
                attn_mix(value, __shfl_sync(0xffffffffu, prob, r), mixed[v]);
            }
            // Preserve the depth-mix BF16 rounding before RMSNorm.
            mixed[v] = attn_unpack(attn_pack(mixed[v]));
        }
        float ss = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int v = 0; v < Vectors; ++v) ss = fmaf(mixed[v].v[j], mixed[v].v[j], ss);
        }
        ss = attn_warp_sum(ss);
        if (lane == 0) norm_warps[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float total = 0.f;
            for (int w = 0; w < blockDim.x / 32; ++w) total += norm_warps[w];
            if (args.splits > 1)
                publish_fin_partial(&ws.control().attn_part[part_bank][row][split][18], phase, total);
            else norm_inv = rsqrtf(total * inv_h + args.norm_eps);
        }
        if (args.splits > 1 && tid == 0) {
            float total = 0.f;
            for (int s = 0; s < args.splits; ++s)
                total += wait_fin_partial(&ws.control().attn_part[part_bank][row][s][18], phase, ws.timeout_ns);
            norm_inv = rsqrtf(total * inv_h + args.norm_eps);
        }
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            const int i = begin + tid + v * blockDim.x;
            if (i < end) {
                const AttnFloat8 w = attn_unpack(load_bf16_vector(weight + i * 8));
                #pragma unroll
                for (int j = 0; j < 8; ++j) mixed[v].v[j] = mixed[v].v[j] * norm_inv * w.v[j];
                store_bf16_vector(args.out + (size_t(row) * vecs + i) * 8, attn_pack(mixed[v]));
            }
        }
        __syncthreads();  // Keep shared reductions live until the row is retired.
    }
    // CTAs without a row still release their dependent grid exactly once.
    if (!pdl_triggered) cudaTriggerProgrammaticLaunchCompletion();
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

}  // namespace
}  // namespace mxfp4_decode
