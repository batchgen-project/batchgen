/*
 * K2.5 Gate Kernel: Fused Sigmoid + Top-K + Normalize + Scale (CUDA).
 *
 * Algorithm (K2.5 noaux_tc with n_group=1):
 *   1. sigmoid(logits) → scores [N, E]
 *   2. scores + e_score_correction → biased_scores [N, E]
 *   3. topk(biased_scores, k=8) → topk_idx [N, 8]
 *   4. gather(scores, topk_idx) → topk_weight [N, 8]  (raw sigmoid, NOT biased)
 *   5. normalize: topk_weight /= sum(topk_weight)
 *   6. scale: topk_weight *= routed_scaling_factor
 *
 * One block per token, 256 threads. Iterative argmax with warp-shuffle reduction.
 * ``gate_sigmoid_topk_warp_cuda`` (E <= 256) produces the same bytes from one
 * 32-thread CTA per token and can write int64 ids directly (see the warp kernel).
 *
 * Input:  router_logits [N, E] FP32 (row stride may exceed E), e_score_correction [E] FP32
 * Output: topk_indices [N, K] int32, topk_weights [N, K] FP32
 *
 * K2.5: E=384, top_k=8, scoring_func=sigmoid, routed_scaling_factor=2.5
 * K3:   E=896, top_k=16 — the router logits are the leading columns of a fused
 *       router/down-projection GEMM output, hence the row-stride support, and
 *       the valid-row count is a device-resident scalar so a CUDA graph can
 *       vary the live token count across replays without a host read.
 *
 * Optional latent epilogue (K3 only): the same fused GEMM row also carries the
 * latent down-projection columns at ``latent_offset``.  When ``latent_out`` is
 * given, this kernel casts that suffix to BF16 while it is already streaming
 * the row, which removes the separate strided FP32->BF16 contiguous copy from
 * the decode graph.  Padding rows write zeros, matching the zero rows the fused
 * GEMM produces for a zero-padded activation.
 *
 * Padding shape.  Two mutually exclusive device-resident descriptions of which
 * rows are live, so one captured graph can replay at different live-row counts
 * without a host read:
 *   * ``num_valid_tokens`` — one int32 scalar; rows [valid, N) are padding.
 *     This is the single-rank layout (K3).
 *   * ``rank_token_counts`` + ``rows_per_rank`` — the EP all-gathered layout
 *     (GLM-5): the row space is ``R`` contiguous blocks of ``rows_per_rank``
 *     rows, and block ``r`` is live only up to ``rank_token_counts[r]``.  The
 *     live rows are therefore NOT a prefix of N, so a caller that needs this
 *     shape cannot express it with ``num_valid_tokens``.
 */

#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "mxfp8_scale.cuh"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <float.h>
#include <limits>
#include <algorithm>
#include <type_traits>

#define WARP_SIZE_GST 32
#define MAX_EXPERTS_SMALL_GST 512   // headroom beyond K2.5's 384
#define MAX_EXPERTS_GST 1024        // headroom beyond K3's 896
#define BLOCK_THREADS_GST 256

namespace {  // anonymous namespace to avoid symbol collision with gate_topk_softmax.cu

__device__ __forceinline__ void warp_reduce_argmax_sigmoid(float& val, int& idx) {
    #pragma unroll
    for (int offset = WARP_SIZE_GST / 2; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

template <int K, int MAX_E>
__global__ void gate_sigmoid_topk_kernel(
    const float* __restrict__ router_logits,       // [N, E] FP32, row stride logits_stride
    const float* __restrict__ e_score_correction,  // [E] FP32 bias for selection
    int32_t* __restrict__ topk_indices,            // [N, K] output
    float* __restrict__ topk_weights,              // [N, K] output
    const int32_t* __restrict__ num_valid_tokens,  // device scalar, or nullptr for "all N"
    const int64_t* __restrict__ rank_token_counts, // [R] per-rank live prefix, or nullptr
    __nv_bfloat16* __restrict__ latent_out,        // [N, L] output, or nullptr to skip
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank
) {
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE_GST;
    const int lane_id = tid % WARP_SIZE_GST;
    const int num_warps = BLOCK_THREADS_GST / WARP_SIZE_GST;

    // Padding rows: the live row count is only known on the device, so the grid
    // always covers the full static bucket.  The whole block takes this branch
    // together, so the early return never straddles a __syncthreads() below.
    // The two descriptions are mutually exclusive (checked by the host wrapper).
    bool row_is_padding = false;
    if (num_valid_tokens != nullptr) {
        row_is_padding = token_id >= *num_valid_tokens;
    } else if (rank_token_counts != nullptr) {
        const int rank = token_id / rows_per_rank;
        const int local_pos = token_id - rank * rows_per_rank;
        row_is_padding = static_cast<int64_t>(local_pos) >= rank_token_counts[rank];
    }
    if (row_is_padding) {
        if (tid == 0) {
            int32_t* out_idx = topk_indices + token_id * K;
            float* out_w = topk_weights + token_id * K;
            #pragma unroll
            for (int k = 0; k < K; k++) {
                out_idx[k] = -1;
                out_w[k] = 0.0f;
            }
        }
        // Deterministic padding latent: the zero-padded activation makes the
        // bias-free fused GEMM produce zero rows anyway.  Use canonical +0 so
        // downstream EP gather sees numerically the same padding as before.
        if (latent_out != nullptr) {
            __nv_bfloat16* out_latent = latent_out + (size_t)token_id * latent_size;
            for (int i = tid; i < latent_size; i += BLOCK_THREADS_GST) {
                out_latent[i] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    // Shared memory: scores (for gather) + biased scores (for top-K selection)
    __shared__ float s_scores[MAX_E];    // sigmoid(logits) — raw scores
    __shared__ float s_biased[MAX_E];    // sigmoid(logits) + bias — for selection
    __shared__ float s_warp_vals[8];
    __shared__ int s_warp_idxs[8];
    __shared__ float s_topk_vals[K];
    __shared__ int s_topk_idxs[K];

    // Step 1: Load logits, compute sigmoid, add bias → shared memory
    const float* token_logits = router_logits + (size_t)token_id * logits_stride;
    for (int i = tid; i < E; i += BLOCK_THREADS_GST) {
        float logit = token_logits[i];
        float score = 1.0f / (1.0f + expf(-logit));  // sigmoid
        s_scores[i] = score;
        s_biased[i] = score + e_score_correction[i];
    }

    // Step 1b: cast the latent suffix of the same row while it is hot.  This is
    // independent of the top-K reduction below and touches no shared memory.
    if (latent_out != nullptr) {
        const float* token_latent = token_logits + latent_offset;
        __nv_bfloat16* out_latent = latent_out + (size_t)token_id * latent_size;
        for (int i = tid; i < latent_size; i += BLOCK_THREADS_GST) {
            out_latent[i] = __float2bfloat16(token_latent[i]);
        }
    }
    __syncthreads();

    // Step 2: Iterative argmax on s_biased to find top-K
    #pragma unroll
    for (int k = 0; k < K; k++) {
        float local_max = -FLT_MAX;
        int local_idx = -1;
        for (int i = tid; i < E; i += BLOCK_THREADS_GST) {
            float v = s_biased[i];
            if (v > local_max || (v == local_max && i < local_idx)) {
                local_max = v;
                local_idx = i;
            }
        }

        // Warp-level reduction
        warp_reduce_argmax_sigmoid(local_max, local_idx);

        if (lane_id == 0) {
            s_warp_vals[warp_id] = local_max;
            s_warp_idxs[warp_id] = local_idx;
        }
        __syncthreads();

        // Final reduction in first warp
        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? s_warp_vals[lane_id] : -FLT_MAX;
            int idx = (lane_id < num_warps) ? s_warp_idxs[lane_id] : -1;
            warp_reduce_argmax_sigmoid(val, idx);

            if (lane_id == 0) {
                s_topk_vals[k] = val;
                s_topk_idxs[k] = idx;
                s_biased[idx] = -FLT_MAX;  // mask out selected
            }
        }
        __syncthreads();
    }

    // Step 3: Gather raw sigmoid scores, normalize, scale (thread 0)
    if (tid == 0) {
        float raw_weights[K];
        float sum_w = 0.0f;

        #pragma unroll
        for (int k = 0; k < K; k++) {
            raw_weights[k] = s_scores[s_topk_idxs[k]];
            sum_w += raw_weights[k];
        }

        float inv_sum = 1.0f / (sum_w + 1e-20f);
        int32_t* out_idx = topk_indices + token_id * K;
        float* out_w = topk_weights + token_id * K;

        #pragma unroll
        for (int k = 0; k < K; k++) {
            out_idx[k] = s_topk_idxs[k];
            out_w[k] = raw_weights[k] * inv_sum * routed_scaling_factor;
        }
    }
}

// MAX_E is a template parameter so that adding K3's 896-expert support does not
// grow the shared-memory footprint (and shrink occupancy) of the E<=512 callers.
template <int MAX_E>
void launch_gate_sigmoid_topk(
    int k,
    const float* router_logits,
    const float* e_score_correction,
    int32_t* topk_indices,
    float* topk_weights,
    const int32_t* num_valid_tokens,
    const int64_t* rank_token_counts,
    __nv_bfloat16* latent_out,
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank,
    cudaStream_t stream
) {
    dim3 grid(N);
    dim3 block(BLOCK_THREADS_GST);

#define GST_LAUNCH(KK)                                                       \
    gate_sigmoid_topk_kernel<KK, MAX_E><<<grid, block, 0, stream>>>(          \
        router_logits, e_score_correction, topk_indices, topk_weights,        \
        num_valid_tokens, rank_token_counts, latent_out,                      \
        routed_scaling_factor, N, E,                                          \
        logits_stride, latent_offset, latent_size, rows_per_rank)

    switch (k) {
        case 2:  GST_LAUNCH(2);  break;
        case 4:  GST_LAUNCH(4);  break;
        case 8:  GST_LAUNCH(8);  break;
        case 16: GST_LAUNCH(16); break;
        default:
            TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
    }
#undef GST_LAUNCH
}

// ──────────────────────────────────────────────────────────────────────────────
// Small-footprint variant: one warp per row (E <= 256)
// ──────────────────────────────────────────────────────────────────────────────
//
// Same routing as gate_sigmoid_topk_kernel, bit for bit, from one 32-thread
// CTA per row instead of eight warps per row.  A row's (at most 256) experts sit
// in registers, eight per lane, so there is no shared memory and no block-wide
// barrier per round; each round is a lane-local scan plus one warp butterfly.
// __launch_bounds__ caps the kernel at 64 registers per thread.
//
// Why latency, not footprint: on the GLM-5.2 DeepEP decode path this kernel
// runs on the main stream while the shared expert's x quant and gate/up
// GEMM (a persistent DeepGEMM) run on a side stream.  Observed: a GEMM CTA is
// not placed on an SM where a CTA of this kernel is still resident, whatever
// this kernel's register or thread count, so the gate must FINISH before
// the GEMM's CTAs are placed (the GEMM waits for the x quant), not merely be
// small.  Hence: one memory round trip for all of a row's inputs, a short
// per-round dependency chain, a programmatic dependent launch (PDL) so the
// grid is resident as soon as the router GEMM drains, and int64 ids written
// directly, which removes the separate int32 -> int64 copy launch.
//
// Bit-identity with the block-per-row kernel:
//   * scores and biased scores are computed by the same expressions in the
//     same translation unit (same compiler flags);
//   * each argmax round reduces with the same comparison -- larger value wins,
//     equal values go to the lower expert id -- which defines a unique winner
//     for every set of candidates, so the reduction tree (8 values per lane
//     then a butterfly, vs. per-thread strides then two warp levels) cannot
//     change which expert is selected; the winner is then retired to
//     -FLT_MAX exactly as the block kernel does;
//   * the weights gather the raw (unbiased) score of each winner, sum them in
//     route order k = 0..K-1 starting from 0.0f, and apply
//     raw * (1 / (sum + 1e-20)) * scale in that order.
// The only intended differences are the launch (PDL, see above) and the index
// type: the caller can ask for int64 ids directly (the DeepEP exchange's
// layout), which removes the int32 -> int64 copy kernel.
//
// Rows whose candidate set runs dry before K rounds (all remaining biased
// scores NaN or <= -FLT_MAX, which needs a NaN logit or a -inf bias) make the
// block kernel index its shared arrays at -1.  This kernel instead writes id -1
// with a 0 raw weight for those routes; finite inputs never reach that case.

#define MAX_EXPERTS_WARP_GST 1024

__device__ __forceinline__ bool gst_better(float v, int i, float best, int best_idx) {
    return v > best || (v == best && i < best_idx);
}

// One-warp register-resident sigmoid top-k routing (bit-identical to the
// legacy block kernel).  For VPT <= 16 (E <= 512) both raw scores and biased
// scores fit in registers (<= 64 regs/thread); for VPT > 16 (512 < E <= 1024)
// only biased[VPT] is held in registers and the K winning raw scores are
// recomputed from L1-hot token_logits using the exact same expression, keeping
// register pressure low with zero shared memory and zero __syncthreads().
template <int K, int VPT, bool STORE_SCORES, typename IdxT>
__device__ __forceinline__ void gate_sigmoid_topk_warp_device(
    const float* __restrict__ token_logits,
    const float* __restrict__ e_score_correction,
    IdxT* __restrict__ out_idx,
    float* __restrict__ out_w,
    const int32_t* __restrict__ num_valid_tokens,
    const int64_t* __restrict__ rank_token_counts,
    float routed_scaling_factor,
    int token_id, int E, int rows_per_rank,
    int lane
) {
    static_assert(K <= WARP_SIZE_GST, "one lane holds one route");
    constexpr unsigned kFull = 0xffffffffu;

    // Every global read of the row is issued before the padding decision, so
    // the row's logits, the bias and the live-row count arrive in ONE memory
    // round trip instead of the count first and the row after it.  A padding
    // row's logits are in bounds (token_id < N) and simply go unused.
    float score[STORE_SCORES ? VPT : 1];
    float biased[VPT];
    #pragma unroll
    for (int j = 0; j < VPT; j++) {
        const int i = lane + j * WARP_SIZE_GST;
        if (i < E) {
            float logit = token_logits[i];
            float s = 1.0f / (1.0f + expf(-logit));  // sigmoid
            if constexpr (STORE_SCORES) {
                score[j] = s;
            }
            biased[j] = s + e_score_correction[i];
        } else {
            if constexpr (STORE_SCORES) {
                score[j] = 0.0f;
            }
            biased[j] = -FLT_MAX;
        }
    }

    // Padding shape: identical to gate_sigmoid_topk_kernel.
    bool row_is_padding = false;
    if (num_valid_tokens != nullptr) {
        row_is_padding = token_id >= *num_valid_tokens;
    } else if (rank_token_counts != nullptr) {
        const int rank = token_id / rows_per_rank;
        const int local_pos = token_id - rank * rows_per_rank;
        row_is_padding = static_cast<int64_t>(local_pos) >= rank_token_counts[rank];
    }
    if (row_is_padding) {
        if (lane < K) {
            out_idx[lane] = static_cast<IdxT>(-1);
            out_w[lane] = 0.0f;
        }
        return;
    }

    // Lane k (< K) ends up holding route k: its expert id and raw score.
    int my_idx = -1;
    float my_raw = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) {
        float best = -FLT_MAX;
        int best_idx = -1;
        #pragma unroll
        for (int j = 0; j < VPT; j++) {
            const int i = lane + j * WARP_SIZE_GST;
            if (i < E && gst_better(biased[j], i, best, best_idx)) {
                best = biased[j];
                best_idx = i;
            }
        }
        // Butterfly: every lane ends with the same (unique) winner.
        #pragma unroll
        for (int offset = WARP_SIZE_GST / 2; offset > 0; offset /= 2) {
            const float other_val = __shfl_xor_sync(kFull, best, offset);
            const int other_idx = __shfl_xor_sync(kFull, best_idx, offset);
            if (gst_better(other_val, other_idx, best, best_idx)) {
                best = other_val;
                best_idx = other_idx;
            }
        }
        // The owning lane retires the winner (and publishes raw score if stored).
        float raw = 0.0f;
        if (best_idx >= 0 && (best_idx % WARP_SIZE_GST) == lane) {
            const int slot = best_idx / WARP_SIZE_GST;
            #pragma unroll
            for (int j = 0; j < VPT; j++) {
                if (j == slot) {
                    if constexpr (STORE_SCORES) {
                        raw = score[j];
                    }
                    biased[j] = -FLT_MAX;  // mask out selected
                }
            }
        }
        if constexpr (STORE_SCORES) {
            raw = __shfl_sync(kFull, raw, best_idx >= 0 ? (best_idx % WARP_SIZE_GST) : 0);
        }
        if (lane == k) {
            my_idx = best_idx;
            if constexpr (STORE_SCORES) {
                my_raw = raw;
            }
        }
    }

    if constexpr (!STORE_SCORES) {
        if (lane < K && my_idx >= 0) {
            float logit = token_logits[my_idx];
            my_raw = 1.0f / (1.0f + expf(-logit));  // exact same sigmoid expression
        }
    }

    // Normalize in route order, exactly as the block kernel's thread 0 does.
    float sum_w = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) {
        sum_w += __shfl_sync(kFull, my_raw, k);
    }
    float inv_sum = 1.0f / (sum_w + 1e-20f);
    if (lane < K) {
        out_idx[lane] = static_cast<IdxT>(my_idx);
        out_w[lane] = my_raw * inv_sum * routed_scaling_factor;
    }
}

template <int K, int VPT, int MIN_BLOCKS, bool STORE_SCORES, typename IdxT>
__global__ void __launch_bounds__(WARP_SIZE_GST, MIN_BLOCKS) gate_sigmoid_topk_warp_kernel(
    const float* __restrict__ router_logits,       // [N, E] FP32, row stride logits_stride
    const float* __restrict__ e_score_correction,  // [E] FP32 bias for selection
    IdxT* __restrict__ topk_indices,               // [N, K] output (int32 or int64)
    float* __restrict__ topk_weights,              // [N, K] output
    const int32_t* __restrict__ num_valid_tokens,  // device scalar, or nullptr for "all N"
    const int64_t* __restrict__ rank_token_counts, // [R] per-rank live prefix, or nullptr
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int rows_per_rank
) {
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const float* token_logits = router_logits + (size_t)token_id * logits_stride;
    IdxT* out_idx = topk_indices + (size_t)token_id * K;
    float* out_w = topk_weights + (size_t)token_id * K;
    gate_sigmoid_topk_warp_device<K, VPT, STORE_SCORES, IdxT>(
        token_logits, e_score_correction, out_idx, out_w,
        num_valid_tokens, rank_token_counts, routed_scaling_factor,
        token_id, E, rows_per_rank, threadIdx.x);
}

// 4-warp PDL variant when a latent suffix cast is fused into the same launch:
// Warp 0 runs register-resident top-K routing with zero __syncthreads(), while
// Warps 1..3 (96 threads) concurrently stream the latent FP32->BF16 cast with
// 128-bit float4 loads / 64-bit uint2 stores.
#define LATENT_BLOCK_THREADS_GST 128
#define LATENT_COPY_THREADS_GST (LATENT_BLOCK_THREADS_GST - WARP_SIZE_GST)

template <int K, int VPT, int MIN_BLOCKS, bool STORE_SCORES, typename IdxT>
__global__ void __launch_bounds__(LATENT_BLOCK_THREADS_GST, MIN_BLOCKS)
gate_sigmoid_topk_warp_latent_kernel(
    const float* __restrict__ router_logits,       // [N, E] FP32, row stride logits_stride
    const float* __restrict__ e_score_correction,  // [E] FP32 bias for selection
    IdxT* __restrict__ topk_indices,               // [N, K] output (int32 or int64)
    float* __restrict__ topk_weights,              // [N, K] output
    const int32_t* __restrict__ num_valid_tokens,  // device scalar, or nullptr for "all N"
    const int64_t* __restrict__ rank_token_counts, // [R] per-rank live prefix, or nullptr
    __nv_bfloat16* __restrict__ latent_out,        // [N, L] BF16 output
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank
) {
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int tid = threadIdx.x;
    const float* token_logits = router_logits + (size_t)token_id * logits_stride;
    if (tid < WARP_SIZE_GST) {
        IdxT* out_idx = topk_indices + (size_t)token_id * K;
        float* out_w = topk_weights + (size_t)token_id * K;
        gate_sigmoid_topk_warp_device<K, VPT, STORE_SCORES, IdxT>(
            token_logits, e_score_correction, out_idx, out_w,
            num_valid_tokens, rank_token_counts, routed_scaling_factor,
            token_id, E, rows_per_rank, tid);
        return;
    }

    // Warps 1..3: cast the latent suffix (or zero-fill padding rows) in parallel.
    const int ctid = tid - WARP_SIZE_GST;
    bool row_is_padding = false;
    if (num_valid_tokens != nullptr) {
        row_is_padding = token_id >= *num_valid_tokens;
    } else if (rank_token_counts != nullptr) {
        const int rank = token_id / rows_per_rank;
        const int local_pos = token_id - rank * rows_per_rank;
        row_is_padding = static_cast<int64_t>(local_pos) >= rank_token_counts[rank];
    }

    __nv_bfloat16* out_latent = latent_out + (size_t)token_id * latent_size;
    if (row_is_padding) {
        if (((reinterpret_cast<uintptr_t>(out_latent) & 7u) == 0u) && ((latent_size & 3) == 0)) {
            const int vec4_n = latent_size >> 2;
            uint2* dst4 = reinterpret_cast<uint2*>(out_latent);
            const uint2 zero4 = make_uint2(0u, 0u);
            for (int i = ctid; i < vec4_n; i += LATENT_COPY_THREADS_GST) {
                dst4[i] = zero4;
            }
        } else {
            const __nv_bfloat16 z = __float2bfloat16(0.0f);
            for (int i = ctid; i < latent_size; i += LATENT_COPY_THREADS_GST) {
                out_latent[i] = z;
            }
        }
        return;
    }

    const float* token_latent = token_logits + latent_offset;
    if (((reinterpret_cast<uintptr_t>(token_latent) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_latent) & 7u) == 0u) &&
        ((latent_size & 3) == 0)) {
        const int vec4_n = latent_size >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(token_latent);
        uint2* dst4 = reinterpret_cast<uint2*>(out_latent);
        for (int i = ctid; i < vec4_n; i += LATENT_COPY_THREADS_GST) {
            const float4 v = src4[i];
            const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
            const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&lo);
            packed.y = *reinterpret_cast<const unsigned int*>(&hi);
            dst4[i] = packed;
        }
    } else {
        for (int i = ctid; i < latent_size; i += LATENT_COPY_THREADS_GST) {
            out_latent[i] = __float2bfloat16(token_latent[i]);
        }
    }
}

template <int VPT, int MIN_BLOCKS, bool STORE_SCORES, typename IdxT>
void launch_gate_sigmoid_topk_warp_vpt(
    int k,
    const float* router_logits,
    const float* e_score_correction,
    IdxT* topk_indices,
    float* topk_weights,
    const int32_t* num_valid_tokens,
    const int64_t* rank_token_counts,
    __nv_bfloat16* latent_out,
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank,
    cudaStream_t stream
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N);
    cfg.blockDim = dim3(latent_out != nullptr ? LATENT_BLOCK_THREADS_GST : WARP_SIZE_GST);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (latent_out != nullptr) {
        constexpr int LATENT_MIN_BLOCKS = (MIN_BLOCKS >= 16) ? 4 : 2;
#define GSTWL_LAUNCH(KK)                                                                                    \
    C10_CUDA_CHECK(cudaLaunchKernelEx(                                                                      \
        &cfg, gate_sigmoid_topk_warp_latent_kernel<KK, VPT, LATENT_MIN_BLOCKS, STORE_SCORES, IdxT>,         \
        router_logits, e_score_correction, topk_indices, topk_weights,                                      \
        num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,                             \
        N, E, logits_stride, latent_offset, latent_size, rows_per_rank))

        switch (k) {
            case 2:  GSTWL_LAUNCH(2);  break;
            case 4:  GSTWL_LAUNCH(4);  break;
            case 8:  GSTWL_LAUNCH(8);  break;
            case 16: GSTWL_LAUNCH(16); break;
            default:
                TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
        }
#undef GSTWL_LAUNCH
        return;
    }

#define GSTW_LAUNCH(KK)                                                                                     \
    C10_CUDA_CHECK(cudaLaunchKernelEx(                                                                      \
        &cfg, gate_sigmoid_topk_warp_kernel<KK, VPT, MIN_BLOCKS, STORE_SCORES, IdxT>,                       \
        router_logits, e_score_correction, topk_indices, topk_weights,                                      \
        num_valid_tokens, rank_token_counts, routed_scaling_factor,                                         \
        N, E, logits_stride, rows_per_rank))

    switch (k) {
        case 2:  GSTW_LAUNCH(2);  break;
        case 4:  GSTW_LAUNCH(4);  break;
        case 8:  GSTW_LAUNCH(8);  break;
        case 16: GSTW_LAUNCH(16); break;
        default:
            TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
    }
#undef GSTW_LAUNCH
}

// ──────────────────────────────────────────────────────────────────────────────
// High-E fast variant: 8-warp 2-level tournament (512 < E <= 1024, K <= 16)
// ──────────────────────────────────────────────────────────────────────────────
//
// At E = 896, K = 16, a 1-warp kernel holds 28 elements/lane and runs
// 16 * 28 = 448 serial comparisons per lane.  An
// 8-warp (256-thread) 2-level tournament gives each thread at most 4 experts:
//   1. Each thread sorts its 4 experts in registers (5 compare-swaps), then
//      each warp extracts its exact warp-local top-K in K warp butterflies
//      (zero inner loop over VPT!).
//   2. ONE __syncthreads().
//   3. Warp 0 merges the 8 * K (<= 128) warp winners with the exact same
//      4-element sort + K warp butterflies, recomputes raw sigmoid for the K
//      global winners from L1-hot token_logits, normalizes in route order, and
//      writes topk_indices / topk_weights.
//   4. Concurrently with step 3, Warps 1..7 (224 threads) stream the optional
//      FP32 -> BF16 latent_out suffix with 128-bit float4 / 64-bit uint2 ops.
// Total barriers: ONE __syncthreads() (vs 32 in the legacy block kernel).
// Mathematical guarantee: because gst_better defines a strict total order on
// (value, expert_id), every global top-K element must appear in its own warp's
// top-K, so the 2-level result is bit-identical to the legacy kernel.

#define TOURNAMENT_THREADS_GST 256
#define TOURNAMENT_WARPS_GST (TOURNAMENT_THREADS_GST / WARP_SIZE_GST)
#define TOURNAMENT_COPY_THREADS_GST (TOURNAMENT_THREADS_GST - WARP_SIZE_GST)

__device__ __forceinline__ void gst_sort4_desc(float v[4], int id[4]) {
    auto cswap = [&](int a, int b) {
        if (gst_better(v[b], id[b], v[a], id[a])) {
            float tv = v[a]; v[a] = v[b]; v[b] = tv;
            int ti = id[a]; id[a] = id[b]; id[b] = ti;
        }
    };
    cswap(0, 2);
    cswap(1, 3);
    cswap(0, 1);
    cswap(2, 3);
    cswap(1, 2);
}

template <int K>
__device__ __forceinline__ void gst_warp_topk_from_sorted4(
    float v[4],
    int id[4],
    int lane,
    float& lane_best_v,
    int& lane_best_id
) {
    constexpr unsigned kFull = 0xffffffffu;
    int ptr = 0;
    float cur_v = v[0];
    int cur_id = id[0];
    lane_best_v = -FLT_MAX;
    lane_best_id = -1;

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float best = cur_v;
        int best_idx = cur_id;
        #pragma unroll
        for (int offset = WARP_SIZE_GST / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(kFull, best, offset);
            const int oi = __shfl_xor_sync(kFull, best_idx, offset);
            if (gst_better(ov, oi, best, best_idx)) {
                best = ov;
                best_idx = oi;
            }
        }
        if (best_idx >= 0 && cur_id == best_idx) {
            ptr += 1;
            cur_v = (ptr == 1) ? v[1] : ((ptr == 2) ? v[2] : ((ptr == 3) ? v[3] : -FLT_MAX));
            cur_id = (ptr == 1) ? id[1] : ((ptr == 2) ? id[2] : ((ptr == 3) ? id[3] : -1));
        }
        if (lane == k) {
            lane_best_v = best;
            lane_best_id = best_idx;
        }
    }
}

template <int K, bool HAS_LATENT, typename IdxT>
__global__ void __launch_bounds__(TOURNAMENT_THREADS_GST, 4)
gate_sigmoid_topk_tournament_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ e_score_correction,
    IdxT* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* __restrict__ num_valid_tokens,
    const int64_t* __restrict__ rank_token_counts,
    __nv_bfloat16* __restrict__ latent_out,
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank
) {
    static_assert(K <= 16, "8 warps * K <= 128 = 4 candidates per lane in warp 0");
    constexpr unsigned kFull = 0xffffffffu;
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE_GST;
    const int lane = tid % WARP_SIZE_GST;

    bool row_is_padding = false;
    if (num_valid_tokens != nullptr) {
        row_is_padding = token_id >= *num_valid_tokens;
    } else if (rank_token_counts != nullptr) {
        const int rank = token_id / rows_per_rank;
        const int local_pos = token_id - rank * rows_per_rank;
        row_is_padding = static_cast<int64_t>(local_pos) >= rank_token_counts[rank];
    }
    if (row_is_padding) {
        if (tid < K) {
            topk_indices[(size_t)token_id * K + tid] = static_cast<IdxT>(-1);
            topk_weights[(size_t)token_id * K + tid] = 0.0f;
        }
        if constexpr (HAS_LATENT) {
            __nv_bfloat16* out_latent = latent_out + (size_t)token_id * latent_size;
            if (((reinterpret_cast<uintptr_t>(out_latent) & 7u) == 0u) && ((latent_size & 3) == 0)) {
                const int vec4_n = latent_size >> 2;
                uint2* dst4 = reinterpret_cast<uint2*>(out_latent);
                const uint2 zero4 = make_uint2(0u, 0u);
                for (int i = tid; i < vec4_n; i += TOURNAMENT_THREADS_GST) {
                    dst4[i] = zero4;
                }
            } else {
                const __nv_bfloat16 z = __float2bfloat16(0.0f);
                for (int i = tid; i < latent_size; i += TOURNAMENT_THREADS_GST) {
                    out_latent[i] = z;
                }
            }
        }
        return;
    }

    const float* token_logits = router_logits + (size_t)token_id * logits_stride;

    // Step 1: Each thread loads <= 4 experts, computes biased sigmoid, sorts 4.
    float v[4];
    int id[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = tid + j * TOURNAMENT_THREADS_GST;
        if (e < E) {
            const float logit = token_logits[e];
            const float s = 1.0f / (1.0f + expf(-logit));
            v[j] = s + e_score_correction[e];
            id[j] = e;
        } else {
            v[j] = -FLT_MAX;
            id[j] = -1;
        }
    }
    gst_sort4_desc(v, id);

    // Warp-local exact top-K (zero inner loop, K warp butterflies).
    float w_best_v;
    int w_best_id;
    gst_warp_topk_from_sorted4<K>(v, id, lane, w_best_v, w_best_id);

    __shared__ float s_cand_v[TOURNAMENT_WARPS_GST * K];
    __shared__ int s_cand_id[TOURNAMENT_WARPS_GST * K];
    if (lane < K) {
        s_cand_v[warp_id * K + lane] = w_best_v;
        s_cand_id[warp_id * K + lane] = w_best_id;
    }

    // Single block barrier!
    __syncthreads();

    if (warp_id == 0) {
        // Step 2: Warp 0 merges the 8 * K (<= 128) candidates into final top-K.
        constexpr int total_cand = TOURNAMENT_WARPS_GST * K;
        float fv[4];
        int fid[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = lane + j * WARP_SIZE_GST;
            if (pos < total_cand) {
                fv[j] = s_cand_v[pos];
                fid[j] = s_cand_id[pos];
            } else {
                fv[j] = -FLT_MAX;
                fid[j] = -1;
            }
        }
        gst_sort4_desc(fv, fid);

        float final_v;
        int my_idx;
        gst_warp_topk_from_sorted4<K>(fv, fid, lane, final_v, my_idx);

        float my_raw = 0.0f;
        if (lane < K && my_idx >= 0) {
            const float logit = token_logits[my_idx];
            my_raw = 1.0f / (1.0f + expf(-logit));
        }

        // Normalize in route order k = 0..K-1 (exact match to legacy kernel).
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            sum_w += __shfl_sync(kFull, my_raw, k);
        }
        const float inv_sum = 1.0f / (sum_w + 1e-20f);
        if (lane < K) {
            topk_indices[(size_t)token_id * K + lane] = static_cast<IdxT>(my_idx);
            topk_weights[(size_t)token_id * K + lane] = my_raw * inv_sum * routed_scaling_factor;
        }
    } else if constexpr (HAS_LATENT) {
        // Warps 1..7 (224 threads) stream the FP32->BF16 latent suffix in parallel.
        const int ctid = tid - WARP_SIZE_GST;
        const float* token_latent = token_logits + latent_offset;
        __nv_bfloat16* out_latent = latent_out + (size_t)token_id * latent_size;
        if (((reinterpret_cast<uintptr_t>(token_latent) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_latent) & 7u) == 0u) &&
            ((latent_size & 3) == 0)) {
            const int vec4_n = latent_size >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(token_latent);
            uint2* dst4 = reinterpret_cast<uint2*>(out_latent);
            for (int i = ctid; i < vec4_n; i += TOURNAMENT_COPY_THREADS_GST) {
                const float4 lv = src4[i];
                const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(lv.x, lv.y));
                const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(lv.z, lv.w));
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&lo);
                packed.y = *reinterpret_cast<const unsigned int*>(&hi);
                dst4[i] = packed;
            }
        } else {
            for (int i = ctid; i < latent_size; i += TOURNAMENT_COPY_THREADS_GST) {
                out_latent[i] = __float2bfloat16(token_latent[i]);
            }
        }
    }
}

template <typename IdxT>
void launch_gate_sigmoid_topk_tournament(
    int k,
    const float* router_logits,
    const float* e_score_correction,
    IdxT* topk_indices,
    float* topk_weights,
    const int32_t* num_valid_tokens,
    const int64_t* rank_token_counts,
    __nv_bfloat16* latent_out,
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank,
    cudaStream_t stream
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N);
    cfg.blockDim = dim3(TOURNAMENT_THREADS_GST);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (latent_out != nullptr) {
#define GSTT_LAUNCH_L(KK)                                                                           \
    C10_CUDA_CHECK(cudaLaunchKernelEx(                                                              \
        &cfg, gate_sigmoid_topk_tournament_kernel<KK, true, IdxT>,                                  \
        router_logits, e_score_correction, topk_indices, topk_weights,                              \
        num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,                     \
        N, E, logits_stride, latent_offset, latent_size, rows_per_rank))
        switch (k) {
            case 2:  GSTT_LAUNCH_L(2);  break;
            case 4:  GSTT_LAUNCH_L(4);  break;
            case 8:  GSTT_LAUNCH_L(8);  break;
            case 16: GSTT_LAUNCH_L(16); break;
            default:
                TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
        }
#undef GSTT_LAUNCH_L
    } else {
#define GSTT_LAUNCH_NL(KK)                                                                          \
    C10_CUDA_CHECK(cudaLaunchKernelEx(                                                              \
        &cfg, gate_sigmoid_topk_tournament_kernel<KK, false, IdxT>,                                 \
        router_logits, e_score_correction, topk_indices, topk_weights,                              \
        num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,                     \
        N, E, logits_stride, latent_offset, latent_size, rows_per_rank))
        switch (k) {
            case 2:  GSTT_LAUNCH_NL(2);  break;
            case 4:  GSTT_LAUNCH_NL(4);  break;
            case 8:  GSTT_LAUNCH_NL(8);  break;
            case 16: GSTT_LAUNCH_NL(16); break;
            default:
                TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
        }
#undef GSTT_LAUNCH_NL
    }
}

template <typename IdxT>
void launch_gate_sigmoid_topk_warp(
    int k,
    const float* router_logits,
    const float* e_score_correction,
    IdxT* topk_indices,
    float* topk_weights,
    const int32_t* num_valid_tokens,
    const int64_t* rank_token_counts,
    __nv_bfloat16* latent_out,
    float routed_scaling_factor,
    int N, int E, int logits_stride,
    int latent_offset, int latent_size,
    int rows_per_rank,
    cudaStream_t stream
) {
    if (E <= 256) {
        launch_gate_sigmoid_topk_warp_vpt<8, 32, true, IdxT>(
            k, router_logits, e_score_correction, topk_indices, topk_weights,
            num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,
            N, E, logits_stride, latent_offset, latent_size, rows_per_rank, stream);
    } else if (E <= 384) {
        launch_gate_sigmoid_topk_warp_vpt<12, 16, true, IdxT>(
            k, router_logits, e_score_correction, topk_indices, topk_weights,
            num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,
            N, E, logits_stride, latent_offset, latent_size, rows_per_rank, stream);
    } else if (E <= 512) {
        launch_gate_sigmoid_topk_warp_vpt<16, 16, true, IdxT>(
            k, router_logits, e_score_correction, topk_indices, topk_weights,
            num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,
            N, E, logits_stride, latent_offset, latent_size, rows_per_rank, stream);
    } else {
        launch_gate_sigmoid_topk_tournament<IdxT>(
            k, router_logits, e_score_correction, topk_indices, topk_weights,
            num_valid_tokens, rank_token_counts, latent_out, routed_scaling_factor,
            N, E, logits_stride, latent_offset, latent_size, rows_per_rank, stream);
    }
}

}  // anonymous namespace


// ──────────────────────────────────────────────────────────────────────────────
// Python wrappers
// ──────────────────────────────────────────────────────────────────────────────

namespace {

// Device-resident description of which rows are live (shared by both kernels).
struct GstPaddingShape {
    const int32_t* valid_ptr = nullptr;
    const int64_t* rank_counts_ptr = nullptr;
    int rows_per_rank = 0;
};

GstPaddingShape resolve_gst_padding_shape(
    int N,
    const c10::Device& device,
    const torch::Tensor& num_valid_tokens,
    const torch::Tensor& rank_token_counts,
    int64_t rows_per_rank
) {
    GstPaddingShape pad;
    // A device-resident scalar keeps the live row count off the host, so one
    // captured graph can be replayed at different valid-token counts.
    if (num_valid_tokens.defined() && num_valid_tokens.numel() > 0) {
        TORCH_CHECK(num_valid_tokens.is_cuda(), "num_valid_tokens must be a CUDA tensor");
        TORCH_CHECK(num_valid_tokens.dtype() == torch::kInt32,
                    "num_valid_tokens must be int32");
        TORCH_CHECK(num_valid_tokens.numel() == 1,
                    "num_valid_tokens must contain one element");
        TORCH_CHECK(num_valid_tokens.device() == device,
                    "num_valid_tokens must be on the router_logits device");
        pad.valid_ptr = num_valid_tokens.data_ptr<int32_t>();
    }

    // EP all-gathered padding shape: R contiguous blocks of ``rows_per_rank``
    // rows, block r live only up to ``rank_token_counts[r]``.  The live rows are
    // not a prefix of N, so this cannot be folded into ``num_valid_tokens``;
    // passing both is a caller bug rather than something to silently resolve.
    if (rank_token_counts.defined() && rank_token_counts.numel() > 0) {
        TORCH_CHECK(pad.valid_ptr == nullptr,
                    "rank_token_counts and num_valid_tokens are mutually exclusive "
                    "padding descriptions; pass exactly one");
        TORCH_CHECK(rank_token_counts.is_cuda(), "rank_token_counts must be a CUDA tensor");
        TORCH_CHECK(rank_token_counts.dtype() == torch::kInt64,
                    "rank_token_counts must be int64");
        TORCH_CHECK(rank_token_counts.dim() == 1, "rank_token_counts must be 1-D");
        TORCH_CHECK(rank_token_counts.is_contiguous(), "rank_token_counts must be contiguous");
        TORCH_CHECK(rank_token_counts.device() == device,
                    "rank_token_counts must be on the router_logits device");
        TORCH_CHECK(rows_per_rank > 0,
                    "rows_per_rank must be positive when rank_token_counts is given, got ",
                    rows_per_rank);
        // Exact tiling: a short or long last block would make the rank index
        // read past the counts, or silently mis-attribute rows to a rank.
        TORCH_CHECK(rank_token_counts.size(0) * rows_per_rank == static_cast<int64_t>(N),
                    "rank_token_counts.size(0)=", rank_token_counts.size(0),
                    " x rows_per_rank=", rows_per_rank, " must equal N=", N);
        pad.rank_counts_ptr = rank_token_counts.data_ptr<int64_t>();
        pad.rows_per_rank = static_cast<int>(rows_per_rank);
    } else {
        TORCH_CHECK(rows_per_rank == 0,
                    "rows_per_rank is only meaningful with rank_token_counts, got ",
                    rows_per_rank);
    }
    return pad;
}

}  // anonymous namespace

std::vector<torch::Tensor> gate_sigmoid_topk_cuda(
    torch::Tensor router_logits,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens,
    torch::Tensor latent_out,
    int64_t latent_offset,
    torch::Tensor rank_token_counts,
    int64_t rows_per_rank
) {
    TORCH_CHECK(router_logits.is_cuda(), "router_logits must be CUDA tensor");
    TORCH_CHECK(router_logits.dtype() == torch::kFloat32, "router_logits must be FP32");
    TORCH_CHECK(router_logits.dim() == 2, "router_logits must be 2-D");
    // Rows may be strided (a fused GEMM's leading columns), but each row must be
    // contiguous so a thread block can stride over experts.
    TORCH_CHECK(router_logits.stride(1) == 1, "router_logits rows must be contiguous");
    TORCH_CHECK(e_score_correction.is_cuda() && e_score_correction.dtype() == torch::kFloat32);
    TORCH_CHECK(e_score_correction.device() == router_logits.device(),
                "e_score_correction must be on the router_logits device");

    const int N = router_logits.size(0);
    const int E = router_logits.size(1);
    const int logits_stride = static_cast<int>(router_logits.stride(0));
    TORCH_CHECK(E <= MAX_EXPERTS_GST, "E=", E, " exceeds MAX_EXPERTS=", MAX_EXPERTS_GST);
    // The iterative argmax masks one expert per round, so fewer experts than
    // routes would leave a round with no candidate to select.
    TORCH_CHECK(E >= k, "E=", E, " must be at least k=", k);
    TORCH_CHECK(e_score_correction.size(0) == E);

    if (!topk_indices.defined() || topk_indices.numel() == 0) {
        topk_indices = torch::empty({N, k}, torch::dtype(torch::kInt32).device(router_logits.device()));
    }
    if (!topk_weights.defined() || topk_weights.numel() == 0) {
        topk_weights = torch::empty({N, k}, torch::dtype(torch::kFloat32).device(router_logits.device()));
    }

    const GstPaddingShape pad = resolve_gst_padding_shape(
        N, router_logits.device(), num_valid_tokens, rank_token_counts, rows_per_rank);
    const int32_t* valid_ptr = pad.valid_ptr;
    const int64_t* rank_counts_ptr = pad.rank_counts_ptr;
    const int rows_per_rank_i = pad.rows_per_rank;

    // Optional latent epilogue: ``router_logits`` is the leading-expert view of
    // a wider fused GEMM output, so the latent columns live in the same rows at
    // ``latent_offset``.  Everything is validated against the row stride so a
    // caller that passes a genuinely contiguous [N, E] buffer fails closed
    // instead of reading the next row.
    __nv_bfloat16* latent_ptr = nullptr;
    int latent_off = 0;
    int latent_size = 0;
    if (latent_out.defined() && latent_out.numel() > 0) {
        TORCH_CHECK(latent_out.is_cuda(), "latent_out must be a CUDA tensor");
        TORCH_CHECK(latent_out.dtype() == torch::kBFloat16, "latent_out must be BF16");
        TORCH_CHECK(latent_out.dim() == 2, "latent_out must be 2-D");
        TORCH_CHECK(latent_out.is_contiguous(), "latent_out must be contiguous");
        TORCH_CHECK(latent_out.device() == router_logits.device(),
                    "latent_out must be on the router_logits device");
        TORCH_CHECK(latent_out.size(0) == N,
                    "latent_out must have ", N, " rows, got ", latent_out.size(0));
        // Bound the int64 offset before narrowing so a wild value cannot wrap
        // into a plausible-looking int.
        TORCH_CHECK(latent_offset >= 0 && latent_offset <= logits_stride,
                    "latent_offset=", latent_offset,
                    " is outside the router_logits row stride ", logits_stride);
        latent_off = static_cast<int>(latent_offset);
        latent_size = static_cast<int>(latent_out.size(1));
        TORCH_CHECK(latent_off >= E,
                    "latent_offset=", latent_off,
                    " must start at or after the ", E, " router columns");
        TORCH_CHECK(latent_off + latent_size <= logits_stride,
                    "latent columns [", latent_off, ", ", latent_off + latent_size,
                    ") exceed the router_logits row stride ", logits_stride);
        latent_ptr = reinterpret_cast<__nv_bfloat16*>(latent_out.data_ptr());
    }

    if (N == 0) {
        return {topk_indices, topk_weights};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // Every E <= MAX_EXPERTS_GST (1024) routes through the register-resident
    // PDL warp kernel (and its 4-warp parallel latent-cast companion when
    // latent_out is given) with zero __syncthreads(), bit-identical to the
    // legacy block kernel.
    launch_gate_sigmoid_topk_warp<int32_t>(
        k, router_logits.data_ptr<float>(), e_score_correction.data_ptr<float>(),
        topk_indices.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        valid_ptr, rank_counts_ptr, latent_ptr, routed_scaling_factor,
        N, E, logits_stride, latent_off, latent_size, rows_per_rank_i, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {topk_indices, topk_weights};
}


std::vector<torch::Tensor> gate_sigmoid_topk_warp_cuda(
    torch::Tensor router_logits,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens,
    torch::Tensor rank_token_counts,
    int64_t rows_per_rank
) {
    TORCH_CHECK(router_logits.is_cuda(), "router_logits must be CUDA tensor");
    TORCH_CHECK(router_logits.dtype() == torch::kFloat32, "router_logits must be FP32");
    TORCH_CHECK(router_logits.dim() == 2, "router_logits must be 2-D");
    TORCH_CHECK(router_logits.stride(1) == 1, "router_logits rows must be contiguous");
    TORCH_CHECK(e_score_correction.is_cuda() && e_score_correction.dtype() == torch::kFloat32,
                "e_score_correction must be an FP32 CUDA tensor");
    TORCH_CHECK(e_score_correction.device() == router_logits.device(),
                "e_score_correction must be on the router_logits device");
    TORCH_CHECK(e_score_correction.dim() == 1 && e_score_correction.is_contiguous(),
                "e_score_correction must be a contiguous 1-D tensor");

    const int N = router_logits.size(0);
    const int E = router_logits.size(1);
    const int logits_stride = static_cast<int>(router_logits.stride(0));
    TORCH_CHECK(E <= MAX_EXPERTS_WARP_GST, "E=", E,
                " exceeds the one-warp-per-row kernel's MAX_EXPERTS=", MAX_EXPERTS_WARP_GST,
                "; use gate_sigmoid_topk");
    TORCH_CHECK(E >= k, "E=", E, " must be at least k=", k);
    TORCH_CHECK(e_score_correction.size(0) == E);

    // The outputs are caller-owned (graph-static pool buffers), written
    // row-major at token_id * k: validate rather than trust the layout.
    TORCH_CHECK(topk_indices.is_cuda() && topk_indices.device() == router_logits.device(),
                "topk_indices must be on the router_logits device");
    TORCH_CHECK(topk_indices.dtype() == torch::kInt32 || topk_indices.dtype() == torch::kInt64,
                "topk_indices must be int32 or int64, got ", topk_indices.dtype());
    TORCH_CHECK(topk_indices.dim() == 2 && topk_indices.size(0) == N && topk_indices.size(1) == k
                    && topk_indices.is_contiguous(),
                "topk_indices must be a contiguous [", N, ", ", k, "] tensor, got ",
                topk_indices.sizes());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == router_logits.device(),
                "topk_weights must be on the router_logits device");
    TORCH_CHECK(topk_weights.dtype() == torch::kFloat32, "topk_weights must be FP32");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == N && topk_weights.size(1) == k
                    && topk_weights.is_contiguous(),
                "topk_weights must be a contiguous [", N, ", ", k, "] tensor, got ",
                topk_weights.sizes());

    const GstPaddingShape pad = resolve_gst_padding_shape(
        N, router_logits.device(), num_valid_tokens, rank_token_counts, rows_per_rank);
    if (N == 0) {
        return {topk_indices, topk_weights};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (topk_indices.dtype() == torch::kInt64) {
        launch_gate_sigmoid_topk_warp<int64_t>(
            k, router_logits.data_ptr<float>(), e_score_correction.data_ptr<float>(),
            topk_indices.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
            pad.valid_ptr, pad.rank_counts_ptr, nullptr, routed_scaling_factor,
            N, E, logits_stride, 0, 0, pad.rows_per_rank, stream);
    } else {
        launch_gate_sigmoid_topk_warp<int32_t>(
            k, router_logits.data_ptr<float>(), e_score_correction.data_ptr<float>(),
            topk_indices.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            pad.valid_ptr, pad.rank_counts_ptr, nullptr, routed_scaling_factor,
            N, E, logits_stride, 0, 0, pad.rows_per_rank, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {topk_indices, topk_weights};
}


// ──────────────────────────────────────────────────────────────────────────────
// Fused BF16 router + vectorized uint4 MXFP8 latent quantization (PDL, K3)
// ──────────────────────────────────────────────────────────────────────────────
//
// Consumes the BF16 fused_front row [E_router | L_latent | shared_gate_up]:
//   - All 8 warps compute 2-level tournament top-K on BF16 router logits
//     (exact IEEE expf + FP32 e_score_correction bias).
//   - After ONE __syncthreads():
//     * Warp 0 merges the 8*K candidates, renormalizes, writes topk_indices /
//       topk_weights.
//     * Warps 1..7 (224 threads) quantize the L-wide BF16 latent suffix into
//       MXFP8 (FP8 E4M3 values + UE8M0 block-32 scales, non-swizzled) using
//       128-bit uint4 loads (8 BF16/thread, 4 lanes = 1 block of 32; 56 blocks
//       per iteration -> 2 iterations for L=3584) and Blackwell native
//       cvt.rp.satfinite.ue8m0x2.f32, 100% bit-identical to FlashInfer's
//       mxfp8_quantize(is_sf_swizzled_layout=False).

namespace {

__device__ __forceinline__ uint32_t gst_float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t gst_pack_key_u64(float v, int id) {
    const uint32_t inv_id = (id >= 0) ? (0xffffffffu - static_cast<uint32_t>(id)) : 0u;
    return (static_cast<uint64_t>(gst_float_to_ordered_u32(v)) << 32) |
           static_cast<uint64_t>(inv_id);
}

__device__ __forceinline__ int gst_unpack_id_u64(uint64_t key) {
    const uint32_t low = static_cast<uint32_t>(key & 0xffffffffull);
    return (low == 0u) ? -1 : static_cast<int>(0xffffffffu - low);
}

__device__ __forceinline__ void gst_sort4_u64_desc(uint64_t k[4]) {
    auto cswap = [](uint64_t& a, uint64_t& b) {
        if (b > a) {
            uint64_t t = a; a = b; b = t;
        }
    };
    cswap(k[0], k[1]);
    cswap(k[2], k[3]);
    cswap(k[0], k[2]);
    cswap(k[1], k[3]);
    cswap(k[1], k[2]);
}

__device__ __forceinline__ uint64_t gst_warp_bitonic_merge32_desc(uint64_t key, int lane) {
    constexpr unsigned kFull = 0xffffffffu;
    #pragma unroll
    for (int stride = 16; stride >= 1; stride >>= 1) {
        const uint64_t other = __shfl_xor_sync(kFull, key, stride);
        const bool lower = ((lane & stride) == 0);
        key = lower ? (key > other ? key : other) : (key < other ? key : other);
    }
    return key;
}

__device__ __forceinline__ uint64_t gst_warp_bitonic_sort32_desc(uint64_t key, int lane) {
    constexpr unsigned kFull = 0xffffffffu;
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
        #pragma unroll
        for (int stride = size >> 1; stride >= 1; stride >>= 1) {
            const uint64_t other = __shfl_xor_sync(kFull, key, stride);
            const bool lower = ((lane & stride) == 0);
            const bool want_max = asc ? !lower : lower;
            key = want_max ? (key > other ? key : other) : (key < other ? key : other);
        }
    }
    return key;
}

template <int K>
__device__ __forceinline__ uint64_t gst_warp_topk_bitonic_from_sorted4(
    const uint64_t k[4], int lane
) {
    constexpr unsigned kFull = 0xffffffffu;
    uint64_t best = gst_warp_bitonic_sort32_desc(k[0], lane);
    #pragma unroll
    for (int lvl = 1; lvl < 4; ++lvl) {
        const uint64_t kth = __shfl_sync(kFull, best, K - 1);
        if (!__any_sync(kFull, k[lvl] > kth)) {
            break;
        }
        const uint64_t cand = gst_warp_bitonic_sort32_desc(k[lvl], lane);
        const uint64_t cand_rev = __shfl_sync(kFull, cand, 31 - lane);
        const uint64_t merged = (lane < 16) ? best : cand_rev;
        best = gst_warp_bitonic_merge32_desc(merged, lane);
    }
    return best;
}

template <int K>
__global__ void __launch_bounds__(TOURNAMENT_THREADS_GST, 4)
gate_sigmoid_topk_mxfp8_bf16_kernel(
    const __nv_bfloat16* __restrict__ front_bf16,
    const float* __restrict__ e_score_correction,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* __restrict__ num_valid_tokens,
    __nv_fp8_e4m3* __restrict__ latent_fp8_out,
    uint8_t* __restrict__ latent_sf_out,
    const __nv_bfloat16* __restrict__ latent_gathered_bf16,
    float routed_scaling_factor,
    int N, int E, int row_stride,
    int latent_offset, int latent_size, int gathered_cols
) {
    static_assert(K <= 16, "8 warps * K <= 128 = 4 candidates per lane in warp 0");
    constexpr unsigned kFull = 0xffffffffu;
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if ((num_valid_tokens != nullptr) && (token_id >= *num_valid_tokens)) {
        if (tid < K) {
            topk_indices[(size_t)token_id * K + tid] = -1;
            topk_weights[(size_t)token_id * K + tid] = 0.0f;
        }
        __nv_fp8_e4m3* qrow = latent_fp8_out + (size_t)token_id * latent_size;
        if (((reinterpret_cast<uintptr_t>(qrow) & 15u) == 0u) && ((latent_size & 15) == 0)) {
            uint4* qdst = reinterpret_cast<uint4*>(qrow);
            const int n_u4 = latent_size >> 4;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < n_u4; i += TOURNAMENT_THREADS_GST) {
                __stcs(qdst + i, z4);
            }
        } else {
            const __nv_fp8_e4m3 z = __nv_fp8_e4m3(0.0f);
            for (int i = tid; i < latent_size; i += TOURNAMENT_THREADS_GST) {
                qrow[i] = z;
            }
        }
        const int n_blk = latent_size >> 5;
        uint8_t* sfdst = latent_sf_out + (size_t)token_id * n_blk;
        for (int i = tid; i < n_blk; i += TOURNAMENT_THREADS_GST) {
            sfdst[i] = 0u;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    const __nv_bfloat16* row_ptr = front_bf16 + (size_t)token_id * row_stride;

    // Step 1: Coalesced 4-expert/thread load + fast __expf sigmoid + SMEM raw
    // score cache + uint64 bitonic warp top-K (zero second global read / expf).
    __shared__ float s_raw[MAX_EXPERTS_GST];
    __shared__ uint64_t s_cand_key[TOURNAMENT_WARPS_GST * K];

    const uint64_t k_sentinel = gst_pack_key_u64(-FLT_MAX, -1);
    uint64_t keys[4];
    const int base_e = tid * 4;
    const bool vec4_ok =
        ((reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(e_score_correction) & 15u) == 0u) &&
        (base_e + 3 < E);
    if (vec4_ok) {
        const uint2 raw_u2 = *reinterpret_cast<const uint2*>(row_ptr + base_e);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_u2);
        const float2 l01 = __bfloat1622float2(rp[0]);
        const float2 l23 = __bfloat1622float2(rp[1]);
        const float4 corr = __ldg(reinterpret_cast<const float4*>(e_score_correction + base_e));
        const float s0 = __frcp_rn(1.0f + __expf(-l01.x));
        const float s1 = __frcp_rn(1.0f + __expf(-l01.y));
        const float s2 = __frcp_rn(1.0f + __expf(-l23.x));
        const float s3 = __frcp_rn(1.0f + __expf(-l23.y));
        s_raw[base_e + 0] = s0;
        s_raw[base_e + 1] = s1;
        s_raw[base_e + 2] = s2;
        s_raw[base_e + 3] = s3;
        keys[0] = gst_pack_key_u64(s0 + corr.x, base_e + 0);
        keys[1] = gst_pack_key_u64(s1 + corr.y, base_e + 1);
        keys[2] = gst_pack_key_u64(s2 + corr.z, base_e + 2);
        keys[3] = gst_pack_key_u64(s3 + corr.w, base_e + 3);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = base_e + j;
            if (e < E) {
                const float logit = __bfloat162float(row_ptr[e]);
                const float s = __frcp_rn(1.0f + __expf(-logit));
                s_raw[e] = s;
                keys[j] = gst_pack_key_u64(s + __ldg(e_score_correction + e), e);
            } else {
                keys[j] = k_sentinel;
            }
        }
    }
    gst_sort4_u64_desc(keys);
    const uint64_t warp_best = gst_warp_topk_bitonic_from_sorted4<K>(keys, lane);
    if (lane < K) {
        s_cand_key[warp_id * K + lane] = warp_best;
    }
    __syncthreads();

    if (warp_id == 0) {
        constexpr int total_cand = TOURNAMENT_WARPS_GST * K;
        uint64_t final_key;
        if constexpr (total_cand <= 32) {
            const uint64_t fk = (lane < total_cand) ? s_cand_key[lane] : k_sentinel;
            final_key = gst_warp_bitonic_sort32_desc(fk, lane);
        } else if constexpr (total_cand == 64) {
            uint64_t a = s_cand_key[lane];
            uint64_t b = s_cand_key[lane + 32];
            if (b > a) { uint64_t t = a; a = b; b = t; }
            uint64_t best = gst_warp_bitonic_sort32_desc(a, lane);
            const uint64_t kth = __shfl_sync(kFull, best, K - 1);
            if (__any_sync(kFull, b > kth)) {
                const uint64_t cand = gst_warp_bitonic_sort32_desc(b, lane);
                const uint64_t cand_rev = __shfl_sync(kFull, cand, 31 - lane);
                best = gst_warp_bitonic_merge32_desc((lane < 16) ? best : cand_rev, lane);
            }
            final_key = best;
        } else {
            uint64_t fkeys[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = lane + j * WARP_SIZE_GST;
                fkeys[j] = (pos < total_cand) ? s_cand_key[pos] : k_sentinel;
            }
            gst_sort4_u64_desc(fkeys);
            final_key = gst_warp_topk_bitonic_from_sorted4<K>(fkeys, lane);
        }

        const int my_idx = gst_unpack_id_u64(final_key);
        const float my_raw = (lane < K && my_idx >= 0) ? s_raw[my_idx] : 0.0f;
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            sum_w += __shfl_sync(kFull, my_raw, k);
        }
        const float inv_sum = __frcp_rn(sum_w + 1e-20f);
        if (lane < K) {
            topk_indices[(size_t)token_id * K + lane] = my_idx;
            topk_weights[(size_t)token_id * K + lane] = my_raw * inv_sum * routed_scaling_factor;
        }
    } else {
        // Warps 1..7 (224 threads): 4 consecutive lanes = 1 MXFP8 block of 32 BF16.
        // 56 blocks per iteration -> only 2 iterations for L=3584.
        const int ctid = tid - WARP_SIZE_GST;
        const int sub_lane = ctid & 3;
        const int blk_in_iter = ctid >> 2;
        const int num_blocks = latent_size >> 5;
        const __nv_bfloat16* latent_in = row_ptr + latent_offset;
        __nv_fp8_e4m3* out_q = latent_fp8_out + (size_t)token_id * latent_size;
        uint8_t* out_sf = latent_sf_out + (size_t)token_id * num_blocks;
        const bool use_gathered = (latent_gathered_bf16 != nullptr);
        const int cols_blocks = gathered_cols >> 5;
        const bool aligned_u4 =
            (((reinterpret_cast<uintptr_t>(use_gathered ? latent_gathered_bf16 : latent_in) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(out_q) & 7u) == 0u));

        for (int blk = blk_in_iter; blk < num_blocks; blk += 56) {
            const int elem0 = (blk << 5) + (sub_lane << 3);
            const __nv_bfloat16* blk_src;
            if (use_gathered) {
                const int r = blk / cols_blocks;
                const int local_blk = blk - r * cols_blocks;
                blk_src = latent_gathered_bf16 +
                    (((size_t)r * N + token_id) * gathered_cols) +
                    (local_blk << 5) + (sub_lane << 3);
            } else {
                blk_src = latent_in + elem0;
            }
            float f[8];
            float amax = 0.0f;
            if (aligned_u4) {
                const uint4 u = __ldcs(reinterpret_cast<const uint4*>(blk_src));
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __bfloat1622float2(p[i]);
                    f[2 * i] = f2.x;
                    f[2 * i + 1] = f2.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float val = __bfloat162float(blk_src[i]);
                    f[i] = val;
                    amax = fmaxf(amax, fabsf(val));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, 2));
            const uint8_t ue8m0 = gst_compute_ue8m0_from_amax(amax);
            const float inv_scale = mxfp8_inv_scale(ue8m0);
            if (aligned_u4) {
                uint2 q_packed;
                __nv_fp8_e4m3* qp = reinterpret_cast<__nv_fp8_e4m3*>(&q_packed);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qp[i] = __nv_fp8_e4m3(mxfp8_mul_ftz(f[i], inv_scale));
                }
                __stcs(reinterpret_cast<uint2*>(out_q + elem0), q_packed);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out_q[elem0 + i] = __nv_fp8_e4m3(mxfp8_mul_ftz(f[i], inv_scale));
                }
            }
            if (sub_lane == 0) {
                out_sf[blk] = ue8m0;
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // anonymous namespace

std::vector<torch::Tensor> gate_sigmoid_topk_mxfp8_bf16_cuda(
    torch::Tensor router_logits_bf16,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens,
    torch::Tensor latent_q_out,
    torch::Tensor latent_sf_out,
    int64_t latent_offset,
    torch::Tensor latent_gathered_bf16
) {
    TORCH_CHECK(router_logits_bf16.is_cuda(), "router_logits_bf16 must be CUDA tensor");
    TORCH_CHECK(router_logits_bf16.dtype() == torch::kBFloat16,
                "router_logits_bf16 must be BF16, got ", router_logits_bf16.dtype());
    TORCH_CHECK(router_logits_bf16.dim() == 2 && router_logits_bf16.stride(1) == 1,
                "router_logits_bf16 must be 2-D with contiguous rows");
    TORCH_CHECK(e_score_correction.is_cuda() && e_score_correction.dtype() == torch::kFloat32,
                "e_score_correction must be FP32 CUDA tensor");
    TORCH_CHECK(e_score_correction.device() == router_logits_bf16.device(),
                "e_score_correction must be on router_logits_bf16 device");
    TORCH_CHECK(e_score_correction.dim() == 1 && e_score_correction.is_contiguous(),
                "e_score_correction must be contiguous 1-D");

    const int N = static_cast<int>(router_logits_bf16.size(0));
    const int E = static_cast<int>(router_logits_bf16.size(1));
    const int row_stride = static_cast<int>(router_logits_bf16.stride(0));
    TORCH_CHECK(E <= MAX_EXPERTS_GST && E >= k, "E=", E, " invalid for k=", k);
    TORCH_CHECK(e_score_correction.size(0) == E);

    TORCH_CHECK(latent_q_out.is_cuda() && latent_q_out.dtype() == torch::kFloat8_e4m3fn,
                "latent_q_out must be CUDA float8_e4m3fn");
    TORCH_CHECK(latent_q_out.dim() == 2 && latent_q_out.is_contiguous() && latent_q_out.size(0) == N,
                "latent_q_out must be contiguous [N, L]");
    const int latent_size = static_cast<int>(latent_q_out.size(1));
    TORCH_CHECK((latent_size % 32) == 0 && latent_size > 0,
                "latent_size must be a positive multiple of 32, got ", latent_size);

    const __nv_bfloat16* gathered_ptr = nullptr;
    int gathered_cols = 0;
    if (latent_gathered_bf16.defined() && latent_gathered_bf16.numel() > 0) {
        TORCH_CHECK(latent_gathered_bf16.is_cuda() && latent_gathered_bf16.dtype() == torch::kBFloat16,
                    "latent_gathered_bf16 must be CUDA BF16");
        TORCH_CHECK(latent_gathered_bf16.dim() == 3 && latent_gathered_bf16.is_contiguous(),
                    "latent_gathered_bf16 must be contiguous [tp, N, cols]");
        TORCH_CHECK(latent_gathered_bf16.size(1) == N,
                    "latent_gathered_bf16 dim 1 must equal N=", N);
        gathered_cols = static_cast<int>(latent_gathered_bf16.size(2));
        TORCH_CHECK(gathered_cols > 0 && (gathered_cols % 32) == 0,
                    "latent_gathered_bf16 cols must be a positive multiple of 32, got ", gathered_cols);
        TORCH_CHECK(latent_gathered_bf16.size(0) * gathered_cols == latent_size,
                    "latent_gathered_bf16 tp*cols must equal latent_size=", latent_size);
        gathered_ptr = reinterpret_cast<const __nv_bfloat16*>(latent_gathered_bf16.data_ptr());
    } else {
        TORCH_CHECK(latent_offset >= E && latent_offset + latent_size <= row_stride,
                    "latent slice [", latent_offset, ", ", latent_offset + latent_size,
                    ") outside row_stride=", row_stride);
    }

    TORCH_CHECK(latent_sf_out.is_cuda() && latent_sf_out.dtype() == torch::kByte,
                "latent_sf_out must be CUDA uint8");
    TORCH_CHECK(latent_sf_out.dim() == 2 && latent_sf_out.is_contiguous() &&
                latent_sf_out.size(0) == N && latent_sf_out.size(1) == latent_size / 32,
                "latent_sf_out must be contiguous [N, L/32]");

    if (!topk_indices.defined() || topk_indices.numel() == 0) {
        topk_indices = torch::empty({N, k}, torch::dtype(torch::kInt32).device(router_logits_bf16.device()));
    }
    if (!topk_weights.defined() || topk_weights.numel() == 0) {
        topk_weights = torch::empty({N, k}, torch::dtype(torch::kFloat32).device(router_logits_bf16.device()));
    }
    TORCH_CHECK(topk_indices.is_cuda() && topk_indices.dtype() == torch::kInt32 && topk_indices.is_contiguous(),
                "topk_indices must be contiguous CUDA int32");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous(),
                "topk_weights must be contiguous CUDA float32");

    const int32_t* valid_ptr = nullptr;
    if (num_valid_tokens.defined() && num_valid_tokens.numel() > 0) {
        TORCH_CHECK(num_valid_tokens.is_cuda() && num_valid_tokens.dtype() == torch::kInt32 &&
                    num_valid_tokens.numel() == 1 && num_valid_tokens.device() == router_logits_bf16.device(),
                    "num_valid_tokens must be a 1-element CUDA int32 tensor");
        valid_ptr = num_valid_tokens.data_ptr<int32_t>();
    }

    if (N == 0) {
        return {topk_indices, topk_weights};
    }

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N);
    cfg.blockDim = dim3(TOURNAMENT_THREADS_GST);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

#define GST_MXFP8_LAUNCH(KK)                                                                        \
    C10_CUDA_CHECK(cudaLaunchKernelEx(                                                              \
        &cfg, gate_sigmoid_topk_mxfp8_bf16_kernel<KK>,                                              \
        reinterpret_cast<const __nv_bfloat16*>(router_logits_bf16.data_ptr()),                      \
        e_score_correction.data_ptr<float>(),                                                       \
        topk_indices.data_ptr<int32_t>(),                                                           \
        topk_weights.data_ptr<float>(),                                                             \
        valid_ptr,                                                                                  \
        reinterpret_cast<__nv_fp8_e4m3*>(latent_q_out.data_ptr()),                                  \
        latent_sf_out.data_ptr<uint8_t>(),                                                          \
        gathered_ptr,                                                                               \
        routed_scaling_factor,                                                                      \
        N, E, row_stride, static_cast<int>(latent_offset), latent_size, gathered_cols))

    switch (k) {
        case 2:  GST_MXFP8_LAUNCH(2);  break;
        case 4:  GST_MXFP8_LAUNCH(4);  break;
        case 8:  GST_MXFP8_LAUNCH(8);  break;
        case 16: GST_MXFP8_LAUNCH(16); break;
        default:
            TORCH_CHECK(false, "Unsupported k=", k, ". Supported: 2, 4, 8, 16");
    }
#undef GST_MXFP8_LAUNCH

    return {topk_indices, topk_weights};
}

// ============================================================================
// Decoupled uint64 bitonic BF16 router (K=16, E<=1024), multi-CTA
// rank-major MXFP8 quantizer, and fused RMSNorm + row-sharded up_proj + add.
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t w4c_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t w4c_pack_key(float v, int id) {
    uint32_t inv_id = (id >= 0) ? (0xffffffffu - static_cast<uint32_t>(id)) : 0u;
    return (static_cast<uint64_t>(w4c_float_to_ordered_u32(v)) << 32) | static_cast<uint64_t>(inv_id);
}

__device__ __forceinline__ int w4c_unpack_id(uint64_t key) {
    uint32_t inv_id = static_cast<uint32_t>(key & 0xffffffffull);
    return (inv_id == 0u) ? -1 : static_cast<int>(0xffffffffu - inv_id);
}

__device__ __forceinline__ void w4c_cas(uint64_t& a, uint64_t& b) {
    uint64_t hi = (a >= b) ? a : b;
    uint64_t lo = (a >= b) ? b : a;
    a = hi;
    b = lo;
}

__device__ __forceinline__ uint64_t w4c_warp_bitonic_sort32_desc(uint64_t val, int lane) {
    constexpr unsigned kFull = 0xffffffffu;
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint64_t other = __shfl_xor_sync(kFull, val, stride);
            bool lane_is_lo = ((lane & stride) == 0);
            bool want_max = (lane_is_lo == dir);
            val = want_max ? ((val >= other) ? val : other)
                           : ((val <= other) ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t w4c_warp_merge_top16_desc(uint64_t v_desc_lo16_hi16, int lane) {
    constexpr unsigned kFull = 0xffffffffu;
    uint64_t rev = __shfl_xor_sync(kFull, v_desc_lo16_hi16, 15);
    uint64_t x = (lane >= 16) ? rev : v_desc_lo16_hi16;
    uint64_t other16 = __shfl_xor_sync(kFull, x, 16);
    x = (x >= other16) ? x : other16;
    #pragma unroll
    for (int stride = 8; stride > 0; stride >>= 1) {
        uint64_t other = __shfl_xor_sync(kFull, x, stride);
        bool lane_is_lo = ((lane & stride) == 0);
        x = lane_is_lo ? ((x >= other) ? x : other)
                       : ((x <= other) ? x : other);
    }
    return x;
}

template <bool kUseHistogram>
__global__ void __launch_bounds__(256, 4)
gate_sigmoid_topk_bf16_bitonic_k16_kernel(
    const __nv_bfloat16* front_bf16,
    const float* __restrict__ e_score_correction,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* num_valid_tokens,
    float routed_scaling_factor,
    int N, int E, int row_stride
) {
    const int token_id = blockIdx.x;
    if (token_id >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float corr[4] = {};
    if constexpr (!kUseHistogram) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + j * 256;
            if (e < E) corr[j] = e_score_correction[e];
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(front_bf16) :: "memory");
    asm volatile("" : "+l"(num_valid_tokens) :: "memory");
#endif

    if ((num_valid_tokens != nullptr) && (token_id >= *num_valid_tokens)) {
        if (tid < 16) {
            topk_indices[(size_t)token_id * 16 + tid] = -1;
            topk_weights[(size_t)token_id * 16 + tid] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    const __nv_bfloat16* row_ptr = front_bf16 + (size_t)token_id * row_stride;

    uint64_t k[4];
    uint64_t final16 = 0ull;
    bool sparse = false;
    if constexpr (kUseHistogram) {
        __shared__ int s_hist[256];
        __shared__ int s_thresh_bin, s_gt_total, s_gt_cnt, s_eq_cnt;
        __shared__ uint64_t s_cand[16], s_eq[128];
        s_hist[tid] = 0;
        if (tid == 0) {
            s_gt_cnt = 0;
            s_eq_cnt = 0;
        }
        __syncthreads();

        const int e0 = tid * 4;
        float logits[4] = {};
        if (E >= e0 + 4 && (reinterpret_cast<uintptr_t>(row_ptr) & 7) == 0) {
            const uint2 packed = *reinterpret_cast<const uint2*>(row_ptr + e0);
            const auto* bf = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 lo = __bfloat1622float2(bf[0]);
            const float2 hi = __bfloat1622float2(bf[1]);
            logits[0] = lo.x; logits[1] = lo.y;
            logits[2] = hi.x; logits[3] = hi.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (e0 + j < E) logits[j] = __bfloat162float(row_ptr[e0 + j]);
        }
        float raw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = e0 + j;
            if (e < E) {
                const float logit = logits[j];
                const float s = 1.0f / (1.0f + expf(-logit));
                raw[j] = s;
                k[j] = w4c_pack_key(raw[j] + e_score_correction[e], e);
                // Derive bins from the same key, including signed zeros and NaNs.
                atomicAdd(&s_hist[static_cast<uint32_t>(k[j] >> 56)], 1);
            } else {
                raw[j] = 0.0f;
                k[j] = 0ull;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            // Each lane owns eight consecutive bins in descending order.
            int count = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) count += s_hist[255 - lane * 8 - j];
            int inclusive = count;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int prev = __shfl_up_sync(0xffffffffu, inclusive, off);
                if (lane >= off) inclusive += prev;
            }
            int above = inclusive - count;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int bin = 255 - lane * 8 - j;
                const int n = s_hist[bin];
                if (above < 16 && above + n >= 16) {
                    s_thresh_bin = bin;
                    s_gt_total = above;
                }
                above += n;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (e0 + j < E) {
                const int bin = static_cast<int>(k[j] >> 56);
                if (bin > s_thresh_bin) {
                    s_cand[atomicAdd(&s_gt_cnt, 1)] = k[j];
                } else if (bin == s_thresh_bin) {
                    const int pos = atomicAdd(&s_eq_cnt, 1);
                    if (pos < 128) s_eq[pos] = k[j];
                }
            }
        }
        __syncthreads();

        sparse = s_gt_cnt + s_eq_cnt <= 32;
        if (sparse) {
            if (warp_id == 0) {
                uint64_t val = 0ull;
                if (lane < s_gt_total) val = s_cand[lane];
                else if (lane < s_gt_total + s_eq_cnt) val = s_eq[lane - s_gt_total];
                final16 = w4c_warp_bitonic_sort32_desc(val, lane);
            }
        }
    } else {
        // Coalesced one-pass key loads feed the exact register bitonic merge.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + j * 256;
            if (e < E) {
                const float logit = __bfloat162float(row_ptr[e]);
                const float raw = 1.0f / (1.0f + expf(-logit));
                k[j] = w4c_pack_key(raw + corr[j], e);
            } else {
                k[j] = 0ull;
            }
        }
    }
    if (!sparse) {
        // A dense boundary bin retains the exact block merge selection.
        w4c_cas(k[0], k[1]); w4c_cas(k[2], k[3]);
        w4c_cas(k[0], k[2]); w4c_cas(k[1], k[3]);
        w4c_cas(k[1], k[2]);

        uint64_t s0 = w4c_warp_bitonic_sort32_desc(k[0], lane);
        uint64_t s1 = w4c_warp_bitonic_sort32_desc(k[1], lane);
        uint64_t s1_hi = __shfl_xor_sync(0xffffffffu, s1, 16);
        uint64_t top16 = w4c_warp_merge_top16_desc((lane < 16) ? s0 : s1_hi, lane);

        uint64_t s2 = w4c_warp_bitonic_sort32_desc(k[2], lane);
        uint64_t s2_hi = __shfl_xor_sync(0xffffffffu, s2, 16);
        top16 = w4c_warp_merge_top16_desc((lane < 16) ? top16 : s2_hi, lane);

        uint64_t s3 = w4c_warp_bitonic_sort32_desc(k[3], lane);
        uint64_t s3_hi = __shfl_xor_sync(0xffffffffu, s3, 16);
        top16 = w4c_warp_merge_top16_desc((lane < 16) ? top16 : s3_hi, lane);

        __shared__ uint64_t s_top[8][16];
        __shared__ uint64_t s_merge[4][16];
        if (lane < 16) {
            s_top[warp_id][lane] = top16;
        }
        __syncthreads();

        if (warp_id < 4) {
            uint64_t val = (lane < 16) ? s_top[warp_id * 2][lane] : s_top[warp_id * 2 + 1][lane - 16];
            uint64_t m4 = w4c_warp_merge_top16_desc(val, lane);
            if (lane < 16) s_merge[warp_id][lane] = m4;
        }
        __syncthreads();

        if (warp_id < 2) {
            uint64_t val = (lane < 16) ? s_merge[warp_id * 2][lane] : s_merge[warp_id * 2 + 1][lane - 16];
            uint64_t m2 = w4c_warp_merge_top16_desc(val, lane);
            if (lane < 16) s_top[warp_id][lane] = m2;
        }
        __syncthreads();

        if (warp_id == 0) {
            uint64_t val = (lane < 16) ? s_top[0][lane] : s_top[1][lane - 16];
            final16 = w4c_warp_merge_top16_desc(val, lane);
        }
    }

    if (warp_id == 0) {
        int my_idx = (lane < 16) ? w4c_unpack_id(final16) : -1;
        float my_raw = 0.0f;
        if (lane < 16 && my_idx >= 0) {
            const float logit = __bfloat162float(row_ptr[my_idx]);
            my_raw = 1.0f / (1.0f + expf(-logit));
        }
        float sum_w = (lane < 16) ? my_raw : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_w += __shfl_xor_sync(0xffffffffu, sum_w, off);
        }
        const float inv_sum = 1.0f / (sum_w + 1e-20f);
        if (lane < 16) {
            topk_indices[(size_t)token_id * 16 + lane] = my_idx;
            topk_weights[(size_t)token_id * 16 + lane] = my_raw * inv_sum * routed_scaling_factor;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Two-barrier wide BF16 router with coalesced vector loads and shared raw
// sigmoid caching to avoid a second global read and expf during normalization.
template <int kThreads>
__global__ void __launch_bounds__(kThreads, 1024 / kThreads)
gate_sigmoid_topk_bf16_bitonic_k16_wide_kernel(
    const __nv_bfloat16* front_bf16,
    const float* __restrict__ e_score_correction,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* num_valid_tokens,
    float routed_scaling_factor,
    int N, int E, int row_stride
) {
    static_assert(kThreads == 512);
    const int token_id = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid << 1;
    float c0 = 0.f, c1 = 0.f;
    if (e0 + 1 < E) {
        if ((reinterpret_cast<uintptr_t>(e_score_correction) & 7u) == 0u) {
            const float2 cc = reinterpret_cast<const float2*>(e_score_correction)[tid];
            c0 = cc.x;
            c1 = cc.y;
        } else {
            c0 = e_score_correction[e0];
            c1 = e_score_correction[e0 + 1];
        }
    } else if (e0 < E) {
        c0 = e_score_correction[e0];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(front_bf16) :: "memory");
    asm volatile("" : "+l"(num_valid_tokens) :: "memory");
#endif
    if (num_valid_tokens != nullptr && token_id >= *num_valid_tokens) {
        if (tid < 16) {
            topk_indices[(size_t)token_id * 16 + tid] = -1;
            topk_weights[(size_t)token_id * 16 + tid] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }
    __shared__ uint64_t s_top[16][16];
    __shared__ uint64_t s_top2[4][16];
    __shared__ float s_raw[1024];
    const auto* row_ptr = front_bf16 + (size_t)token_id * row_stride;
    uint64_t k0 = 0ull, k1 = 0ull;
    const bool vec_row = (reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u;
    if (e0 + 1 < E) {
        float2 lf;
        if (vec_row) {
            const __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(row_ptr)[tid];
            lf = __bfloat1622float2(lv);
        } else {
            lf = make_float2(__bfloat162float(row_ptr[e0]), __bfloat162float(row_ptr[e0 + 1]));
        }
        const float r0 = 1.0f / (1.0f + expf(-lf.x));
        const float r1 = 1.0f / (1.0f + expf(-lf.y));
        s_raw[e0] = r0;
        s_raw[e0 + 1] = r1;
        k0 = w4c_pack_key(r0 + c0, e0);
        k1 = w4c_pack_key(r1 + c1, e0 + 1);
    } else if (e0 < E) {
        const float r0 = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[e0])));
        s_raw[e0] = r0;
        k0 = w4c_pack_key(r0 + c0, e0);
    }
    w4c_cas(k0, k1);
    uint64_t final16 = w4c_warp_bitonic_sort32_desc(k0, lane);
    const uint64_t second = w4c_warp_bitonic_sort32_desc(k1, lane);
    const uint64_t second_hi = __shfl_xor_sync(0xffffffffu, second, 16);
    final16 = w4c_warp_merge_top16_desc(lane < 16 ? final16 : second_hi, lane);
    if (lane < 16) s_top[warp_id][lane] = final16;
    __syncthreads();
    if (warp_id < 4) {
        const int base = warp_id * 4;
        const uint64_t a = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[base + 0][lane] : s_top[base + 1][lane - 16], lane);
        const uint64_t b = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[base + 2][lane] : s_top[base + 3][lane - 16], lane);
        const uint64_t b_hi = __shfl_xor_sync(0xffffffffu, b, 16);
        const uint64_t merged = w4c_warp_merge_top16_desc(lane < 16 ? a : b_hi, lane);
        if (lane < 16) s_top2[warp_id][lane] = merged;
    }
    __syncthreads();
    if (warp_id == 0) {
        const uint64_t a = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top2[0][lane] : s_top2[1][lane - 16], lane);
        const uint64_t b = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top2[2][lane] : s_top2[3][lane - 16], lane);
        const uint64_t b_hi = __shfl_xor_sync(0xffffffffu, b, 16);
        final16 = w4c_warp_merge_top16_desc(lane < 16 ? a : b_hi, lane);
        const int my_idx = (lane < 16) ? w4c_unpack_id(final16) : -1;
        const float my_raw = (lane < 16 && my_idx >= 0) ? s_raw[my_idx] : 0.0f;
        float sum_w = (lane < 16) ? my_raw : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_w += __shfl_xor_sync(0xffffffffu, sum_w, off);
        }
        const float inv_sum = 1.0f / (sum_w + 1e-20f);
        if (lane < 16) {
            topk_indices[(size_t)token_id * 16 + lane] = my_idx;
            topk_weights[(size_t)token_id * 16 + lane] = my_raw * inv_sum * routed_scaling_factor;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// 4-CTA cluster router (224 threads/CTA = 1 expert/thread for E <= 896) with
// one 32-lane bitonic sort per warp and DSMEM top-16 merge on SM90+.
__global__
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__cluster_dims__(4, 1, 1)
#endif
__launch_bounds__(224, 2)
void gate_sigmoid_topk_bf16_bitonic_k16_cluster4_224t_kernel(
    const __nv_bfloat16* front_bf16,
    const float* __restrict__ e_score_correction,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* num_valid_tokens,
    float routed_scaling_factor,
    int N, int E, int row_stride
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = cluster.block_rank();
    const int token_id = blockIdx.x >> 2;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int e = c_rank * 224 + tid;

    __shared__ uint64_t s_top[7][16];
    __shared__ uint64_t s_cluster[4][16];
    __shared__ uint64_t bar;
    if (tid == 0 && c_rank == 0) {
        const unsigned baddr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(baddr) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(baddr), "r"(3u * 16u * unsigned(sizeof(uint64_t))) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    const float c = (e < E) ? e_score_correction[e] : 0.f;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(front_bf16) :: "memory");
    asm volatile("" : "+l"(num_valid_tokens) :: "memory");

    if (num_valid_tokens != nullptr && token_id >= *num_valid_tokens) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (c_rank == 0 && tid < 16) {
            topk_indices[(size_t)token_id * 16 + tid] = -1;
            topk_weights[(size_t)token_id * 16 + tid] = 0.0f;
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }

    const auto* row_ptr = front_bf16 + (size_t)token_id * row_stride;
    uint64_t key = 0ull;
    if (e < E) {
        const float r = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[e])));
        key = w4c_pack_key(r + c, e);
    }
    const uint64_t sorted = w4c_warp_bitonic_sort32_desc(key, lane);
    if (lane < 16) s_top[warp_id][lane] = sorted;
    __syncthreads();

    if (warp_id == 0) {
        const uint64_t a = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[0][lane] : s_top[1][lane - 16], lane);
        const uint64_t b = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[2][lane] : s_top[3][lane - 16], lane);
        const uint64_t d0 = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[4][lane] : s_top[5][lane - 16], lane);
        const uint64_t d1 = (lane < 16) ? s_top[6][lane] : 0ull;
        const uint64_t b_hi = __shfl_xor_sync(0xffffffffu, b, 16);
        const uint64_t ab = w4c_warp_merge_top16_desc(lane < 16 ? a : b_hi, lane);
        const uint64_t d1_hi = __shfl_xor_sync(0xffffffffu, d1, 16);
        const uint64_t cd = w4c_warp_merge_top16_desc(lane < 16 ? d0 : d1_hi, lane);
        const uint64_t cd_hi = __shfl_xor_sync(0xffffffffu, cd, 16);
        const uint64_t loc16 = w4c_warp_merge_top16_desc(lane < 16 ? ab : cd_hi, lane);

        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (c_rank == 0) {
            if (lane < 16) s_cluster[0][lane] = loc16;
            const unsigned baddr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
            unsigned ready;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; "
                             "selp.u32 %0, 1, 0, p; }" : "=r"(ready) : "r"(baddr) : "memory");
            } while (!ready);
            const uint64_t m0 = w4c_warp_merge_top16_desc(
                lane < 16 ? s_cluster[0][lane] : s_cluster[1][lane - 16], lane);
            const uint64_t m1 = w4c_warp_merge_top16_desc(
                lane < 16 ? s_cluster[2][lane] : s_cluster[3][lane - 16], lane);
            const uint64_t m1_hi = __shfl_xor_sync(0xffffffffu, m1, 16);
            const uint64_t final16 = w4c_warp_merge_top16_desc(lane < 16 ? m0 : m1_hi, lane);
            const int my_idx = (lane < 16) ? w4c_unpack_id(final16) : -1;
            const float my_raw = (lane < 16 && my_idx >= 0)
                ? (1.0f / (1.0f + expf(-__bfloat162float(row_ptr[my_idx]))))
                : 0.0f;
            float sum_w = my_raw;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum_w += __shfl_xor_sync(0xffffffffu, sum_w, off);
            }
            const float inv_sum = 1.0f / (sum_w + 1e-20f);
            if (lane < 16) {
                topk_indices[(size_t)token_id * 16 + lane] = my_idx;
                topk_weights[(size_t)token_id * 16 + lane] = my_raw * inv_sum * routed_scaling_factor;
            }
        } else if (lane < 16) {
            unsigned r_key, r_bar;
            const unsigned l_key = static_cast<unsigned>(__cvta_generic_to_shared(&s_cluster[c_rank][lane]));
            const unsigned l_bar = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(r_key) : "r"(l_key));
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(r_bar) : "r"(l_bar));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];"
                         :: "r"(r_key), "l"(loc16), "r"(r_bar) : "memory");
        }
    } else {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    (void)front_bf16; (void)e_score_correction; (void)topk_indices; (void)topk_weights;
    (void)num_valid_tokens; (void)routed_scaling_factor; (void)N; (void)E; (void)row_stride;
    __trap();
#endif
}

// Single-barrier 256-thread wide BF16 router for high-occupancy large-batch steps.
__global__ void __launch_bounds__(256, 4)
gate_sigmoid_topk_bf16_bitonic_k16_wide256_kernel(
    const __nv_bfloat16* front_bf16,
    const float* __restrict__ e_score_correction,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int32_t* num_valid_tokens,
    float routed_scaling_factor,
    int N, int E, int row_stride
) {
    const int token_id = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid << 2;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if (e0 + 3 < E && (reinterpret_cast<uintptr_t>(e_score_correction) & 15u) == 0u) {
        const float4 cc = reinterpret_cast<const float4*>(e_score_correction)[tid];
        c[0] = cc.x; c[1] = cc.y; c[2] = cc.z; c[3] = cc.w;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (e0 + j < E) c[j] = e_score_correction[e0 + j];
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(front_bf16) :: "memory");
    asm volatile("" : "+l"(num_valid_tokens) :: "memory");
#endif
    if (num_valid_tokens != nullptr && token_id >= *num_valid_tokens) {
        if (tid < 16) {
            topk_indices[(size_t)token_id * 16 + tid] = -1;
            topk_weights[(size_t)token_id * 16 + tid] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }
    __shared__ uint64_t s_top[8][16];
    __shared__ float s_raw[1024];
    const auto* row_ptr = front_bf16 + (size_t)token_id * row_stride;
    uint64_t k[4] = {0ull, 0ull, 0ull, 0ull};
    if (e0 + 3 < E && (reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u) {
        const uint2 raw4 = reinterpret_cast<const uint2*>(row_ptr)[tid];
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw4.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw4.y);
        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        const float r0 = 1.0f / (1.0f + expf(-f0.x));
        const float r1 = 1.0f / (1.0f + expf(-f0.y));
        const float r2 = 1.0f / (1.0f + expf(-f1.x));
        const float r3 = 1.0f / (1.0f + expf(-f1.y));
        s_raw[e0 + 0] = r0; s_raw[e0 + 1] = r1; s_raw[e0 + 2] = r2; s_raw[e0 + 3] = r3;
        k[0] = w4c_pack_key(r0 + c[0], e0 + 0);
        k[1] = w4c_pack_key(r1 + c[1], e0 + 1);
        k[2] = w4c_pack_key(r2 + c[2], e0 + 2);
        k[3] = w4c_pack_key(r3 + c[3], e0 + 3);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (e0 + j < E) {
                const float rj = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[e0 + j])));
                s_raw[e0 + j] = rj;
                k[j] = w4c_pack_key(rj + c[j], e0 + j);
            }
        }
    }
    w4c_cas(k[0], k[1]);
    w4c_cas(k[2], k[3]);
    w4c_cas(k[0], k[2]);
    w4c_cas(k[1], k[3]);
    const uint64_t f0 = w4c_warp_bitonic_sort32_desc(k[0], lane);
    const uint64_t f1 = w4c_warp_bitonic_sort32_desc(k[1], lane);
    const uint64_t f1_hi = __shfl_xor_sync(0xffffffffu, f1, 16);
    const uint64_t a = w4c_warp_merge_top16_desc(lane < 16 ? f0 : f1_hi, lane);
    const uint64_t f2 = w4c_warp_bitonic_sort32_desc(k[2], lane);
    const uint64_t f3 = w4c_warp_bitonic_sort32_desc(k[3], lane);
    const uint64_t f3_hi = __shfl_xor_sync(0xffffffffu, f3, 16);
    const uint64_t b = w4c_warp_merge_top16_desc(lane < 16 ? f2 : f3_hi, lane);
    const uint64_t b_hi = __shfl_xor_sync(0xffffffffu, b, 16);
    const uint64_t m = w4c_warp_merge_top16_desc(lane < 16 ? a : b_hi, lane);
    if (lane < 16) s_top[warp_id][lane] = m;
    __syncthreads();
    if (warp_id == 0) {
        const uint64_t m0 = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[0][lane] : s_top[1][lane - 16], lane);
        const uint64_t m1 = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[2][lane] : s_top[3][lane - 16], lane);
        const uint64_t m2 = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[4][lane] : s_top[5][lane - 16], lane);
        const uint64_t m3 = w4c_warp_merge_top16_desc(
            lane < 16 ? s_top[6][lane] : s_top[7][lane - 16], lane);
        const uint64_t m1_hi = __shfl_xor_sync(0xffffffffu, m1, 16);
        const uint64_t n0 = w4c_warp_merge_top16_desc(lane < 16 ? m0 : m1_hi, lane);
        const uint64_t m3_hi = __shfl_xor_sync(0xffffffffu, m3, 16);
        const uint64_t n1 = w4c_warp_merge_top16_desc(lane < 16 ? m2 : m3_hi, lane);
        const uint64_t n1_hi = __shfl_xor_sync(0xffffffffu, n1, 16);
        const uint64_t final16 = w4c_warp_merge_top16_desc(lane < 16 ? n0 : n1_hi, lane);
        const int my_idx = (lane < 16) ? w4c_unpack_id(final16) : -1;
        const float my_raw = (lane < 16 && my_idx >= 0) ? s_raw[my_idx] : 0.0f;
        float sum_w = (lane < 16) ? my_raw : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_w += __shfl_xor_sync(0xffffffffu, sum_w, off);
        }
        const float inv_sum = 1.0f / (sum_w + 1e-20f);
        if (lane < 16) {
            topk_indices[(size_t)token_id * 16 + lane] = my_idx;
            topk_weights[(size_t)token_id * 16 + lane] = my_raw * inv_sum * routed_scaling_factor;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void mxfp8_quant_gathered_bf16_kernel(
    const __nv_bfloat16* __restrict__ gathered,
    const int32_t* __restrict__ num_valid_tokens,
    __nv_fp8_e4m3* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int N,
    int cols,
    int total_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int token_id = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int local_blk = tid >> 2;
    const int sub_lane = tid & 3;
    const int cols_blocks = cols >> 5;
    if (local_blk >= cols_blocks) return;

    const int global_blk = r * cols_blocks + local_blk;
    const int elem0 = (global_blk << 5) + (sub_lane << 3);

    if ((num_valid_tokens != nullptr) && (token_id >= *num_valid_tokens)) {
        const uint2 z2 = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(out_q + (size_t)token_id * total_cols + elem0) = z2;
        if (sub_lane == 0) {
            out_sf[(size_t)token_id * (total_cols >> 5) + global_blk] = 0u;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    const __nv_bfloat16* src = gathered + (((size_t)r * N + token_id) * cols) + (local_blk << 5) + (sub_lane << 3);
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(p[i]);
        f[2 * i] = f2.x;
        f[2 * i + 1] = f2.y;
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t ue8m0 = gst_compute_ue8m0_from_amax(amax);
    const float inv_scale = mxfp8_inv_scale(ue8m0);
    uint2 q_packed;
    __nv_fp8_e4m3* qp = reinterpret_cast<__nv_fp8_e4m3*>(&q_packed);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qp[i] = __nv_fp8_e4m3(mxfp8_mul_ftz(f[i], inv_scale));

    *reinterpret_cast<uint2*>(out_q + (size_t)token_id * total_cols + elem0) = q_packed;
    if (sub_lane == 0) {
        out_sf[(size_t)token_id * (total_cols >> 5) + global_blk] = ue8m0;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct __align__(32) w4c_u64x4 {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ w4c_u64x4 w4c_ld_256_cs(const void* ptr) {
    w4c_u64x4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64 {%0, %1, %2, %3}, [%4];"
        : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d)
        : "l"(ptr)
    );
#else
    const uint64_t* p = reinterpret_cast<const uint64_t*>(ptr);
    r.a = p[0]; r.b = p[1]; r.c = p[2]; r.d = p[3];
#endif
    return r;
}

__device__ __forceinline__ float w4c_dot16_bf16(const w4c_u64x4& w, const w4c_u64x4& x) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 wf = __bfloat1622float2(wp[i]);
        float2 xf = __bfloat1622float2(xp[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

template <int M_STATIC>
__global__ void fused_rmsnorm_up_proj_add_kernel(
    const __nv_bfloat16* __restrict__ routed_full,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int L,
    int lo,
    int cols,
    int H
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    constexpr int WARPS = 8;
    constexpr int NTHREADS = WARPS * 32;
    constexpr int GROUP_SIZE = 8;
    constexpr int ROWS_PER_GRP = 2;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_in_warp = tid & 31;

    __shared__ float s_warp_sq[M_STATIC][WARPS];
    __shared__ float s_inv_rms[M_STATIC];
    extern __shared__ __align__(32) char smem_raw[];
    __nv_bfloat16* s_X = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int l_u4 = L >> 3;
    const float inv_L = 1.0f / static_cast<float>(L);
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const uint4* r_u4 = reinterpret_cast<const uint4*>(routed_full + static_cast<int64_t>(m) * L);
        float sum_sq = 0.0f;
        for (int idx = tid; idx < l_u4; idx += NTHREADS) {
            uint4 u = r_u4[idx];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f2 = __bfloat1622float2(p[i]);
                sum_sq = fmaf(f2.x, f2.x, sum_sq);
                sum_sq = fmaf(f2.y, f2.y, sum_sq);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        if (lane_in_warp == 0) s_warp_sq[m][warp_id] = sum_sq;
    }
    __syncthreads();

    if (tid < M_STATIC) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_warp_sq[tid][w];
        s_inv_rms[tid] = rsqrtf(tot * inv_L + eps);
    }
    __syncthreads();

    const int cols_u4 = cols >> 3;
    const int total_u4 = M_STATIC * cols_u4;
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w + lo);
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_X);
    for (int idx = tid; idx < total_u4; idx += NTHREADS) {
        int m = idx / cols_u4;
        int c = idx - m * cols_u4;
        float inv_r = s_inv_rms[m];
        uint4 rx = reinterpret_cast<const uint4*>(routed_full + static_cast<int64_t>(m) * L + lo)[c];
        uint4 nw = nw_u4[c];
        const __nv_bfloat162* rxp = reinterpret_cast<const __nv_bfloat162*>(&rx);
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw);
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(rxp[i]);
            float2 wf = __bfloat1622float2(nwp[i]);
            op[i] = __floats2bfloat162_rn(xf.x * inv_r * wf.x, xf.y * inv_r * wf.y);
        }
        sx_u4[idx] = out_u;
    }
    __syncthreads();

    const int k_vec16 = cols >> 4;
    const w4c_u64x4* sx_256 = reinterpret_cast<const w4c_u64x4*>(s_X);
    constexpr int GROUPS_PER_CTA = NTHREADS / GROUP_SIZE;
    const int g_id = blockIdx.x * GROUPS_PER_CTA + (tid / GROUP_SIZE);
    const int total_groups = gridDim.x * GROUPS_PER_CTA;
    const int lane = tid % GROUP_SIZE;

    for (int row0 = g_id * ROWS_PER_GRP; row0 < H; row0 += total_groups * ROWS_PER_GRP) {
        float acc[ROWS_PER_GRP][M_STATIC];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_GRP; ++r) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) acc[r][m] = 0.0f;
        }
        const w4c_u64x4* w_ptrs[ROWS_PER_GRP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_GRP; ++r) {
            int rr = (row0 + r < H) ? (row0 + r) : (H - 1);
            w_ptrs[r] = reinterpret_cast<const w4c_u64x4*>(up_w + static_cast<int64_t>(rr) * cols);
        }

        for (int kv = lane; kv < k_vec16; kv += GROUP_SIZE) {
            w4c_u64x4 wv[ROWS_PER_GRP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_GRP; ++r) {
                wv[r] = w4c_ld_256_cs(w_ptrs[r] + kv);
            }
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                w4c_u64x4 xv = sx_256[m * k_vec16 + kv];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GRP; ++r) {
                    acc[r][m] += w4c_dot16_bf16(wv[r], xv);
                }
            }
        }

        #pragma unroll
        for (int off = GROUP_SIZE >> 1; off > 0; off >>= 1) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_GRP; ++r) {
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    acc[r][m] += __shfl_down_sync(0xffffffffu, acc[r][m], off, GROUP_SIZE);
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_GRP; ++r) {
                int rr = row0 + r;
                if (rr < H) {
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        float v = acc[r][m] + __bfloat162float(shared_out[m * H + rr]);
                        out[m * H + rr] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // anonymous namespace

std::vector<torch::Tensor> gate_sigmoid_topk_bf16_bitonic_cuda(
    torch::Tensor router_logits_bf16,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens
) {
    TORCH_CHECK(k == 16, "gate_sigmoid_topk_bf16_bitonic_cuda requires k=16, got ", k);
    TORCH_CHECK(router_logits_bf16.is_cuda() && router_logits_bf16.dtype() == torch::kBFloat16,
                "router_logits_bf16 must be CUDA BF16");
    TORCH_CHECK(router_logits_bf16.dim() == 2 && router_logits_bf16.stride(1) == 1,
                "router_logits_bf16 must be 2-D with contiguous rows");
    TORCH_CHECK(e_score_correction.is_cuda() && e_score_correction.dtype() == torch::kFloat32 &&
                e_score_correction.is_contiguous(), "e_score_correction must be contiguous CUDA FP32");
    const int N = static_cast<int>(router_logits_bf16.size(0));
    const int E = static_cast<int>(router_logits_bf16.size(1));
    const int row_stride = static_cast<int>(router_logits_bf16.stride(0));
    TORCH_CHECK(E <= MAX_EXPERTS_GST && E >= k, "E=", E, " invalid for k=", k);
    TORCH_CHECK(e_score_correction.size(0) == E);

    if (!topk_indices.defined() || topk_indices.numel() == 0) {
        topk_indices = torch::empty({N, k}, torch::dtype(torch::kInt32).device(router_logits_bf16.device()));
    }
    if (!topk_weights.defined() || topk_weights.numel() == 0) {
        topk_weights = torch::empty({N, k}, torch::dtype(torch::kFloat32).device(router_logits_bf16.device()));
    }
    const int32_t* valid_ptr = nullptr;
    if (num_valid_tokens.defined() && num_valid_tokens.numel() > 0) {
        TORCH_CHECK(num_valid_tokens.is_cuda() && num_valid_tokens.dtype() == torch::kInt32 &&
                    num_valid_tokens.numel() == 1, "num_valid_tokens must be 1-element CUDA int32");
        valid_ptr = num_valid_tokens.data_ptr<int32_t>();
    }
    if (N == 0) return {topk_indices, topk_weights};

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto kernel = gate_sigmoid_topk_bf16_bitonic_k16_kernel<false>;
    if (E > 512) {
        int cc_major = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                                              router_logits_bf16.get_device()));
        if (cc_major >= 9 && E <= 896 && N <= 16) {
            cfg.gridDim = dim3(N * 4, 1, 1);
            cfg.blockDim = dim3(224, 1, 1);
            kernel = gate_sigmoid_topk_bf16_bitonic_k16_cluster4_224t_kernel;
        } else if (N >= 128) {
            cfg.blockDim = dim3(256);
            kernel = gate_sigmoid_topk_bf16_bitonic_k16_wide256_kernel;
        } else {
            cfg.blockDim = dim3(512);
            kernel = gate_sigmoid_topk_bf16_bitonic_k16_wide_kernel<512>;
        }
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, kernel,
        reinterpret_cast<const __nv_bfloat16*>(router_logits_bf16.data_ptr()),
        e_score_correction.data_ptr<float>(),
        topk_indices.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        valid_ptr,
        routed_scaling_factor,
        N, E, row_stride
    ));
    return {topk_indices, topk_weights};
}

void mxfp8_quant_gathered_bf16_cuda(
    torch::Tensor latent_gathered_bf16,
    torch::Tensor num_valid_tokens,
    torch::Tensor latent_q_out,
    torch::Tensor latent_sf_out
) {
    TORCH_CHECK(latent_gathered_bf16.is_cuda() && latent_gathered_bf16.dtype() == torch::kBFloat16 &&
                latent_gathered_bf16.dim() == 3 && latent_gathered_bf16.is_contiguous(),
                "latent_gathered_bf16 must be contiguous 3-D CUDA BF16 [tp, N, cols]");
    const int tp = static_cast<int>(latent_gathered_bf16.size(0));
    const int N = static_cast<int>(latent_gathered_bf16.size(1));
    const int cols = static_cast<int>(latent_gathered_bf16.size(2));
    const int total_cols = tp * cols;
    TORCH_CHECK(cols > 0 && (cols % 32) == 0, "cols must be a positive multiple of 32, got ", cols);
    TORCH_CHECK(latent_q_out.is_cuda() && latent_q_out.dtype() == torch::kFloat8_e4m3fn &&
                latent_q_out.is_contiguous() && latent_q_out.size(0) == N && latent_q_out.size(1) == total_cols);
    TORCH_CHECK(latent_sf_out.is_cuda() && latent_sf_out.dtype() == torch::kByte &&
                latent_sf_out.is_contiguous() && latent_sf_out.size(0) == N && latent_sf_out.size(1) == total_cols / 32);
    const int32_t* valid_ptr = nullptr;
    if (num_valid_tokens.defined() && num_valid_tokens.numel() > 0) {
        valid_ptr = num_valid_tokens.data_ptr<int32_t>();
    }
    if (N == 0) return;

    const int threads = ((cols >> 5) * 4 + 31) & ~31;
    TORCH_CHECK(threads <= 1024, "cols too large for single CTA: ", cols);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N, tp, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, mxfp8_quant_gathered_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(latent_gathered_bf16.data_ptr()),
        valid_ptr,
        reinterpret_cast<__nv_fp8_e4m3*>(latent_q_out.data_ptr()),
        latent_sf_out.data_ptr<uint8_t>(),
        N, cols, total_cols
    ));
}

void fused_rmsnorm_up_proj_add_cuda(
    torch::Tensor routed_full,
    torch::Tensor norm_weight,
    torch::Tensor up_weight,
    torch::Tensor shared_out,
    torch::Tensor out,
    float eps,
    int64_t lo
) {
    TORCH_CHECK(routed_full.is_cuda() && routed_full.dtype() == torch::kBFloat16 && routed_full.is_contiguous());
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.dtype() == torch::kBFloat16 && norm_weight.is_contiguous());
    TORCH_CHECK(up_weight.is_cuda() && up_weight.dtype() == torch::kBFloat16 && up_weight.is_contiguous());
    TORCH_CHECK(shared_out.is_cuda() && shared_out.dtype() == torch::kBFloat16 && shared_out.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = static_cast<int>(routed_full.size(0));
    const int L = static_cast<int>(routed_full.size(1));
    const int H = static_cast<int>(up_weight.size(0));
    const int cols = static_cast<int>(up_weight.size(1));
    TORCH_CHECK(M == 1 || M == 2, "fused_rmsnorm_up_proj_add_cuda supports M in {1, 2}, got ", M);
    TORCH_CHECK((L % 8) == 0 && (cols % 16) == 0 && lo >= 0 && lo + cols <= L);
    TORCH_CHECK(shared_out.size(0) == M && shared_out.size(1) == H && out.size(0) == M && out.size(1) == H);

    constexpr int THREADS = 256;
    constexpr int ROWS_PER_CTA = (THREADS / 8) * 2;
    const int grid = (H + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const size_t smem = static_cast<size_t>(M) * cols * sizeof(__nv_bfloat16);

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (M == 1) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, fused_rmsnorm_up_proj_add_kernel<1>,
            reinterpret_cast<const __nv_bfloat16*>(routed_full.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(up_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            eps, L, static_cast<int>(lo), cols, H
        ));
    } else {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, fused_rmsnorm_up_proj_add_kernel<2>,
            reinterpret_cast<const __nv_bfloat16*>(routed_full.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(up_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            eps, L, static_cast<int>(lo), cols, H
        ));
    }
}

namespace {

__global__ void rmsnorm_slice_pdl_448t_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int L,
    int lo,
    int cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    constexpr int kWarps = 14;  // 448 threads = 3584 / 8 (1 uint4 per thread, zero re-read!)
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * L);
    const uint4 xu = x4[tid];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xu);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float s_w[kWarps];
    if (lid == 0) s_w[wid] = ss;
    __syncthreads();

    const int lo_u4 = lo >> 3;
    const int cols_u4 = cols >> 3;
    if (tid >= lo_u4 && tid < lo_u4 + cols_u4) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kWarps; ++i) tot += s_w[i];
        const float inv_r = rsqrtf(tot / static_cast<float>(L) + eps);
        const int c = tid - lo_u4;
        const uint4 wu = reinterpret_cast<const uint4*>(w + lo)[c];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 ou;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(p[i]);
            const float2 wf = __bfloat1622float2(wp[i]);
            op[i] = __floats2bfloat162_rn(xf.x * inv_r * wf.x, xf.y * inv_r * wf.y);
        }
        reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * cols)[c] = ou;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void fused_sigmoid_mul_pdl_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int d_vec8,
    int64_t stride_x,
    int64_t stride_g,
    int64_t stride_o
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int64_t row = blockIdx.x;
    const int vec_col = blockIdx.y * blockDim.x + threadIdx.x;
    if (vec_col < d_vec8) {
        const int col = vec_col << 3;
        const uint4 xv = __ldcs(reinterpret_cast<const uint4*>(x + row * stride_x + col));
        const uint4 gv = __ldcs(reinterpret_cast<const uint4*>(gate + row * stride_g + col));
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 gf = __bfloat1622float2(gp[i]);
            const float s0 = __frcp_rn(1.0f + __expf(-gf.x));
            const float s1 = __frcp_rn(1.0f + __expf(-gf.y));
            op[i] = __float22bfloat162_rn(make_float2(xf.x * s0, xf.y * s1));
        }
        __stcs(reinterpret_cast<uint4*>(out + row * stride_o + col), ov);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void fused_sigmoid_mul_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int d,
    int64_t stride_x,
    int64_t stride_g,
    int64_t stride_o
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int64_t row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col < d) {
        const float xv = __bfloat162float(x[row * stride_x + col]);
        const float gv = __bfloat162float(gate[row * stride_g + col]);
        const float sg = __frcp_rn(1.0f + __expf(-gv));
        out[row * stride_o + col] = __float2bfloat16_rn(xv * sg);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename T>
__global__ void sampling_validate_and_mask_kernel(
    T* __restrict__ probs,
    bool* __restrict__ bad_rows,
    int V
) {
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads / 32;
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;

    T* row_ptr = probs + row * static_cast<int64_t>(V);
    float sum_v = 0.0f;
    float max_v = -FLT_MAX;
    int bad_flag = 0;
    for (int i = tid; i < V; i += kThreads) {
        float v;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            v = __bfloat162float(row_ptr[i]);
        } else {
            v = static_cast<float>(row_ptr[i]);
        }
        if (isnan(v) || isinf(v) || v < 0.0f) {
            bad_flag = 1;
        } else {
            sum_v += v;
            if (v > max_v) max_v = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_v += __shfl_xor_sync(0xffffffffu, sum_v, off);
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, off));
        bad_flag |= __shfl_xor_sync(0xffffffffu, bad_flag, off);
    }
    __shared__ float s_sum[kWarps];
    __shared__ float s_max[kWarps];
    __shared__ int s_bad[kWarps];
    __shared__ int s_row_bad;
    if (lid == 0) {
        s_sum[wid] = sum_v;
        s_max[wid] = max_v;
        s_bad[wid] = bad_flag;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        float mx = -FLT_MAX;
        int bf = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tot += s_sum[w];
            if (s_max[w] > mx) mx = s_max[w];
            bf |= s_bad[w];
        }
        const bool is_bad = (bf != 0) || !(tot >= 1e-10f) || !(mx > 0.0f) || isinf(tot);
        s_row_bad = is_bad ? 1 : 0;
        bad_rows[row] = is_bad;
    }
    __syncthreads();

    if (s_row_bad != 0) {
        T one;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            one = __float2bfloat16(1.0f);
        } else {
            one = static_cast<T>(1.0f);
        }
        for (int i = tid; i < V; i += kThreads) {
            row_ptr[i] = one;
        }
    }
}

__global__ void rmsnorm_slice_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int L,
    int lo,
    int cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    constexpr int kThreads = 224;
    constexpr int kWarps = kThreads / 32;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;

    const int l_u4 = L >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * L);
    float ss = 0.0f;
    for (int idx = tid; idx < l_u4; idx += kThreads) {
        const uint4 u = x4[idx];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float s_w[kWarps];
    __shared__ float s_inv_r;
    if (lid == 0) s_w[wid] = ss;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kWarps; ++i) tot += s_w[i];
        s_inv_r = rsqrtf(tot / static_cast<float>(L) + eps);
    }
    __syncthreads();

    const float inv_r = s_inv_r;
    const int cols_u4 = cols >> 3;
    const uint4* x_lo4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * L + lo);
    const uint4* w_lo4 = reinterpret_cast<const uint4*>(w + lo);
    uint4* out4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * cols);
    for (int c = tid; c < cols_u4; c += kThreads) {
        const uint4 xu = x_lo4[c];
        const uint4 wu = w_lo4[c];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 ou;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(xp[i]);
            float2 wf = __bfloat1622float2(wp[i]);
            op[i] = __floats2bfloat162_rn(xf.x * inv_r * wf.x, xf.y * inv_r * wf.y);
        }
        out4[c] = ou;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <bool HAS_LINEAR_BETA>
__global__ void situ_and_mul_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int d,
    int64_t stride_x,
    int64_t stride_y,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int64_t row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col < d) {
        const __nv_bfloat16* base = x + row * stride_x;
        const float gate = __bfloat162float(base[col]);
        float up = __bfloat162float(base[d + col]);
        const float gx = gate * inv_beta;
        const float tanh_g = 1.0f - 2.0f / (expf(2.0f * gx) + 1.0f);
        const float sig_g = 1.0f / (1.0f + expf(-gate));
        const float situ_a = beta * tanh_g * sig_g;
        if constexpr (HAS_LINEAR_BETA) {
            const float ux = up * inv_linear_beta;
            up = linear_beta * (1.0f - 2.0f / (expf(2.0f * ux) + 1.0f));
        }
        y[row * stride_y + col] = __float2bfloat16(situ_a * up);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// DA routing ceiling: decode buckets up to M = 512 tokens with
// M * K <= 8192 expanded routes.
#define MAX_ROUTING_TOKENS_GST 512
#define MAX_ROUTING_EXPANDED_GST 8192

struct RoutingMetadataScratch {
    int warp_sum[32];
    int num_ctas;
    int expert_count[1024];
    int expert_offset[1024];
    int entry[MAX_ROUTING_EXPANDED_GST];
};

// The single 1024-thread CTA uses static shared memory, so the whole scratch
// must fit the 48 KiB per-block default on every supported arch.
static_assert(sizeof(RoutingMetadataScratch) <= 48 * 1024,
              "routing scratch must fit in 48 KiB of static shared memory");
// entry packs (local expert << 16 | within-expert position): every position is
// bounded by the expanded-route count and must fit in the low 16 bits.
static_assert(MAX_ROUTING_EXPANDED_GST <= (1 << 16),
              "packed within-expert position must fit in 16 bits");

__device__ __forceinline__ int warp_inclusive_sum(int value, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        int prev = __shfl_up_sync(0xffffffffu, value, delta);
        if (lane >= delta) value += prev;
    }
    return value;
}

template <typename Weight>
__global__ __launch_bounds__(1024, 1) void build_routing_metadata_kernel(
    const int* ids, const float* weights, Weight* expert_weights,
    int* expanded_to_permuted, int* permuted_to_token, int* cta_expert,
    int* cta_limit, int* counts, int* live_ctas, int* padded_tokens,
    int expanded, int top_k, int num_experts, int first, int num_local,
    int tile, int64_t permuted_cap, int64_t max_ctas) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    __shared__ RoutingMetadataScratch smem;
    const int tx = threadIdx.x;
    if (tx < num_local) smem.expert_count[tx] = 0;
    __syncthreads();
    for (int i = tx; i < expanded; i += 1024) {
        int gid = ids[i];
        float w = gid >= 0 ? weights[i] : 0.0f;
        if constexpr (std::is_same_v<Weight, float>) {
            expert_weights[i] = w;
        } else {
            expert_weights[i] = __float2bfloat16_rn(w);
        }
        int entry = -1;
        if (gid >= first && gid < first + num_local) {
            int local = gid - first;
            int pos = atomicAdd(&smem.expert_count[local], 1);
            entry = (local << 16) | pos;
        }
        smem.entry[i] = entry;
    }
    __syncthreads();

    const int count = tx < num_local ? smem.expert_count[tx] : 0;
    const int ncta = count == 0 ? 0 : 1 + (count - 1) / tile;
    const int lane = tx % 32, warp = tx / 32;
    const int inclusive = warp_inclusive_sum(ncta, lane);
    if (lane == 31) smem.warp_sum[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        int sum = warp_inclusive_sum(smem.warp_sum[lane], lane);
        smem.warp_sum[lane] = sum;
    }
    __syncthreads();
    const int cta_offset = (warp ? smem.warp_sum[warp - 1] : 0) + inclusive - ncta;
    if (tx == 1023) smem.num_ctas = cta_offset + ncta;
    if (tx < num_local) {
        int off = cta_offset * tile;
        smem.expert_offset[tx] = off;
        for (int c = 0; c < ncta; ++c) {
            int cta = cta_offset + c;
            if (cta < max_ctas) {
                cta_expert[cta] = tx;
                cta_limit[cta] = min((cta + 1) * tile, off + count);
            }
        }
    }
    if (tx < num_experts) {
        counts[tx] = tx >= first && tx < first + num_local ? smem.expert_count[tx - first] : 0;
    }
    __syncthreads();

    const int padded = smem.num_ctas * tile;
    for (int64_t p = tx; p <= padded && p < permuted_cap; p += 1024) permuted_to_token[p] = -1;
    __syncthreads();
    if (tx == 0) {
        *live_ctas = smem.num_ctas;
        *padded_tokens = padded;
    }
    for (int i = tx; i < expanded; i += 1024) {
        int entry = smem.entry[i];
        int permuted = -1;
        if (entry >= 0) {
            permuted = smem.expert_offset[entry >> 16] + (entry & 0xffff);
            permuted_to_token[permuted] = i / top_k;
        }
        expanded_to_permuted[i] = permuted;
    }
#if __CUDA_ARCH__ >= 900
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void extract_strided_bf16_pdl_kernel(
    const int4* src, int4* dst, int64_t src_row_vecs, int64_t vec_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int64_t row = blockIdx.x;
    const int64_t vec = blockIdx.y * blockDim.x + threadIdx.x;
    if (vec < vec_cols) {
        dst[row * vec_cols + vec] = src[row * src_row_vecs + vec];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // anonymous namespace

void build_trtllm_moe_routing_metadata_pdl_cuda(
    torch::Tensor topk_indices, torch::Tensor topk_weights, torch::Tensor expert_weights,
    torch::Tensor expanded_idx_to_permuted_idx, torch::Tensor permuted_idx_to_token_idx,
    torch::Tensor cta_idx_xy_to_batch_idx, torch::Tensor cta_idx_xy_to_mn_limit,
    torch::Tensor num_tokens_per_expert, torch::Tensor num_non_exiting_ctas,
    torch::Tensor total_num_padded_tokens, int64_t num_experts, int64_t local_expert_offset,
    int64_t num_local_experts, int64_t tile_tokens) {
    TORCH_CHECK(topk_indices.is_cuda() && topk_indices.is_contiguous() &&
                topk_indices.dim() == 2 && topk_indices.scalar_type() == torch::kInt32,
                "topk_indices must be a contiguous CUDA int32 matrix");
    const auto device = topk_indices.device();
    auto check_tensor = [&](const torch::Tensor& t, const char* name, at::ScalarType dtype) {
        TORCH_CHECK(t.device() == device && t.is_contiguous() && t.scalar_type() == dtype,
                    name, " must be contiguous on ", device, " with dtype ", dtype);
    };
    check_tensor(topk_weights, "topk_weights", torch::kFloat32);
    TORCH_CHECK(expert_weights.scalar_type() == torch::kBFloat16 ||
                expert_weights.scalar_type() == torch::kFloat32, "expert_weights must be BF16 or FP32");
    check_tensor(expert_weights, "expert_weights", expert_weights.scalar_type());
    TORCH_CHECK(topk_weights.sizes() == topk_indices.sizes() &&
                expert_weights.sizes() == topk_indices.sizes(), "routing weight shapes must match ids");
    check_tensor(expanded_idx_to_permuted_idx, "expanded_idx_to_permuted_idx", torch::kInt32);
    check_tensor(permuted_idx_to_token_idx, "permuted_idx_to_token_idx", torch::kInt32);
    check_tensor(cta_idx_xy_to_batch_idx, "cta_idx_xy_to_batch_idx", torch::kInt32);
    check_tensor(cta_idx_xy_to_mn_limit, "cta_idx_xy_to_mn_limit", torch::kInt32);
    check_tensor(num_tokens_per_expert, "num_tokens_per_expert", torch::kInt32);
    check_tensor(num_non_exiting_ctas, "num_non_exiting_ctas", torch::kInt32);
    check_tensor(total_num_padded_tokens, "total_num_padded_tokens", torch::kInt32);
    const int64_t expanded = topk_indices.numel();
    TORCH_CHECK(topk_indices.size(0) >= 1 && topk_indices.size(0) <= MAX_ROUTING_TOKENS_GST &&
                topk_indices.size(1) >= 1 && topk_indices.size(1) <= 32 &&
                expanded <= MAX_ROUTING_EXPANDED_GST,
                "routing requires M in [1, 512], K in [1, 32], and M*K <= 8192");
    TORCH_CHECK(num_experts >= 1 && num_experts <= 1024 && num_local_experts >= 1 &&
                num_local_experts <= num_experts && local_expert_offset >= 0 &&
                local_expert_offset <= num_experts - num_local_experts, "invalid expert range");
    TORCH_CHECK(tile_tokens > 0 && tile_tokens <= INT32_MAX, "invalid tile_tokens");
    TORCH_CHECK(expanded_idx_to_permuted_idx.numel() >= expanded &&
                num_tokens_per_expert.numel() >= num_experts && num_non_exiting_ctas.numel() >= 1 &&
                total_num_padded_tokens.numel() >= 1, "routing index or count table too small");

    // Each occupied expert costs one CTA for its first entry. Every extra CTA
    // requires another tile of entries, including the last partially filled tile.
    const int64_t occupied = std::min(expanded, num_local_experts);
    const int64_t required_ctas = occupied + (expanded - occupied) / tile_tokens;
    const int64_t max_ctas = cta_idx_xy_to_batch_idx.numel();
    TORCH_CHECK(max_ctas == cta_idx_xy_to_mn_limit.numel() && max_ctas >= required_ctas,
                "routing CTA tables must have equal and sufficient capacity");
    TORCH_CHECK(required_ctas * tile_tokens <= INT32_MAX &&
                permuted_idx_to_token_idx.numel() >= required_ctas * tile_tokens,
                "insufficient or unrepresentable padded permutation capacity");

    const c10::cuda::CUDAGuard guard(device);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(1024);
    cfg.stream = at::cuda::getCurrentCUDAStream(device.index());
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto launch = [&](auto* weights_out) {
        using Weight = std::remove_pointer_t<decltype(weights_out)>;
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, build_routing_metadata_kernel<Weight>, topk_indices.data_ptr<int>(),
            topk_weights.data_ptr<float>(), weights_out, expanded_idx_to_permuted_idx.data_ptr<int>(),
            permuted_idx_to_token_idx.data_ptr<int>(), cta_idx_xy_to_batch_idx.data_ptr<int>(),
            cta_idx_xy_to_mn_limit.data_ptr<int>(), num_tokens_per_expert.data_ptr<int>(),
            num_non_exiting_ctas.data_ptr<int>(), total_num_padded_tokens.data_ptr<int>(),
            int(expanded), int(topk_indices.size(1)), int(num_experts), int(local_expert_offset),
            int(num_local_experts), int(tile_tokens), permuted_idx_to_token_idx.numel(), max_ctas));
    };
    if (expert_weights.scalar_type() == torch::kFloat32) {
        launch(expert_weights.data_ptr<float>());
    } else {
        launch(reinterpret_cast<__nv_bfloat16*>(expert_weights.data_ptr<at::BFloat16>()));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void extract_strided_bf16_pdl_cuda(torch::Tensor src, torch::Tensor dst, int64_t col_offset) {
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && src.device() == dst.device(),
                "extract_strided_bf16_pdl expects tensors on the same CUDA device");
    TORCH_CHECK(src.dtype() == torch::kBFloat16 && dst.dtype() == torch::kBFloat16,
                "extract_strided_bf16_pdl expects BF16 tensors");
    TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && src.size(0) == dst.size(0),
                "extract_strided_bf16_pdl expects matrices with equal row counts");
    TORCH_CHECK(src.stride(1) == 1 && dst.is_contiguous(),
                "extract_strided_bf16_pdl expects unit source column stride and contiguous dst");
    const int64_t rows = dst.size(0);
    const int64_t cols = dst.size(1);
    TORCH_CHECK(col_offset >= 0 && col_offset <= src.size(1) - cols,
                "extract_strided_bf16_pdl slice exceeds source columns");
    TORCH_CHECK(col_offset % 8 == 0 && cols % 8 == 0 && src.stride(0) % 8 == 0,
                "extract_strided_bf16_pdl needs offset, width and row stride divisible by 8");
    if (rows == 0 || cols == 0) return;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(src.data_ptr()) % alignof(int4) == 0 &&
                reinterpret_cast<uintptr_t>(dst.data_ptr()) % alignof(int4) == 0,
                "extract_strided_bf16_pdl needs 16-byte aligned tensor pointers");

    const int64_t vec_cols = cols / 8;
    const int64_t tiles = (vec_cols + 255) / 256;
    TORCH_CHECK(rows <= INT32_MAX && tiles <= 65535, "slice exceeds CUDA grid limits");
    const c10::cuda::CUDAGuard guard(src.device());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(rows, tiles, 1);
    cfg.blockDim = dim3(vec_cols <= 256 ? (vec_cols + 31) & ~31 : 256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream(src.device().index());
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, extract_strided_bf16_pdl_kernel,
        reinterpret_cast<const int4*>(src.data_ptr()) + col_offset / 8,
        reinterpret_cast<int4*>(dst.data_ptr()), src.stride(0) / 8, vec_cols));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_slice_pdl_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    float eps,
    int64_t lo
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
                "rmsnorm_slice_pdl_cuda expects contiguous 2-D CUDA BF16 x");
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kBFloat16 && weight.dim() == 1 && weight.is_contiguous(),
                "rmsnorm_slice_pdl_cuda expects contiguous 1-D CUDA BF16 weight");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.is_contiguous(),
                "rmsnorm_slice_pdl_cuda expects contiguous 2-D CUDA BF16 out");
    const int M = static_cast<int>(x.size(0));
    const int L = static_cast<int>(x.size(1));
    const int cols = static_cast<int>(out.size(1));
    TORCH_CHECK(out.size(0) == M && weight.size(0) == L);
    TORCH_CHECK((L % 8) == 0 && (lo % 8) == 0 && (cols % 8) == 0 && lo >= 0 && lo + cols <= L);
    if (M == 0) return;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (L == 3584) {
        cfg.blockDim = dim3(448, 1, 1);
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, rmsnorm_slice_pdl_448t_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            eps, L, static_cast<int>(lo), cols
        ));
    } else {
        cfg.blockDim = dim3(224, 1, 1);
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, rmsnorm_slice_pdl_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            eps, L, static_cast<int>(lo), cols
        ));
    }
}

void situ_and_mul_pdl_cuda(
    torch::Tensor x,
    torch::Tensor out,
    float beta,
    bool has_linear_beta,
    float linear_beta
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
                "situ_and_mul_pdl_cuda expects 2-D CUDA BF16 x with stride(1)==1");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1,
                "situ_and_mul_pdl_cuda expects 2-D CUDA BF16 out with stride(1)==1");
    const int rows = static_cast<int>(x.size(0));
    const int d = static_cast<int>(x.size(1) / 2);
    TORCH_CHECK(x.size(1) == 2 * d && out.size(0) == rows && out.size(1) == d);
    if (rows == 0 || d == 0) return;

    constexpr int kBlock = 256;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(rows, (d + kBlock - 1) / kBlock, 1);
    cfg.blockDim = dim3(kBlock, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const float inv_beta = 1.0f / beta;
    const float inv_lb = has_linear_beta ? (1.0f / linear_beta) : 1.0f;
    if (has_linear_beta) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, situ_and_mul_pdl_kernel<true>,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            d, x.stride(0), out.stride(0), beta, inv_beta, linear_beta, inv_lb
        ));
    } else {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, situ_and_mul_pdl_kernel<false>,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            d, x.stride(0), out.stride(0), beta, inv_beta, linear_beta, inv_lb
        ));
    }
}

void fused_sigmoid_mul_pdl_cuda(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
    TORCH_CHECK(gate.is_cuda() && gate.dtype() == torch::kBFloat16 && gate.dim() == 2 && gate.stride(1) == 1);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1);
    const int rows = static_cast<int>(x.size(0));
    const int d = static_cast<int>(x.size(1));
    TORCH_CHECK(gate.size(0) == rows && gate.size(1) == d && out.size(0) == rows && out.size(1) == d);
    if (rows == 0 || d == 0) return;

    constexpr int kBlock = 256;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const int64_t sx = x.stride(0);
    const int64_t sg = gate.stride(0);
    const int64_t so = out.stride(0);
    const bool can_vec8 =
        ((d & 7) == 0) &&
        ((sx & 7) == 0) && ((sg & 7) == 0) && ((so & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(op) & 15u) == 0u);

    cudaLaunchConfig_t cfg = {};
    cfg.blockDim = dim3(kBlock, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (can_vec8) {
        const int d_vec8 = d >> 3;
        cfg.gridDim = dim3(rows, (d_vec8 + kBlock - 1) / kBlock, 1);
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, fused_sigmoid_mul_pdl_vec8_kernel,
            xp, gp, op, d_vec8, sx, sg, so
        ));
    } else {
        cfg.gridDim = dim3(rows, (d + kBlock - 1) / kBlock, 1);
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, fused_sigmoid_mul_pdl_kernel,
            xp, gp, op, d, sx, sg, so
        ));
    }
}

namespace {

__device__ __forceinline__ bool sampling_argmax_better(
        float value, int index, float best, int best_index) {
    uint32_t bits = __float_as_uint(value), best_bits = __float_as_uint(best);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t best_magnitude = best_bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u)
        return best_magnitude <= 0x7f800000u || index < best_index;
    if (best_magnitude > 0x7f800000u) return false;
    // Integer ordering preserves subnormals under fast math. Signed zeros tie.
    if (magnitude == 0) bits = 0;
    if (best_magnitude == 0) best_bits = 0;
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    const uint32_t best_ordered = (best_bits & 0x80000000u) ? ~best_bits : (best_bits ^ 0x80000000u);
    return ordered > best_ordered || (ordered == best_ordered && index < best_index);
}

__device__ __forceinline__ float sampling_div_rn(float numerator, float denominator) {
    // Explicit rounding and no FTZ, even when this extension uses fast math.
    float quotient;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(quotient) : "f"(numerator), "f"(denominator));
    return quotient;
}

__device__ __forceinline__ void sampling_argmax_update(
        float value, int index, float& best, int& best_index) {
    if (sampling_argmax_better(value, index, best, best_index)) {
        best = value;
        best_index = index;
    }
}

__device__ __forceinline__ void sampling_argmax_warp(float& best, int& best_index) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, best, offset);
        const int index = __shfl_down_sync(0xffffffffu, best_index, offset);
        sampling_argmax_update(other, index, best, best_index);
    }
}

__global__ void __launch_bounds__(256) sampling_div_argmax_fp32_kernel(
        const float* __restrict__ probs, const float* __restrict__ q,
        int64_t* __restrict__ out, int vocab) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    probs += size_t(blockIdx.x) * vocab;
    q += size_t(blockIdx.x) * vocab;
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    const bool vectorized = vocab % 4 == 0 &&
        ((reinterpret_cast<uintptr_t>(probs) | reinterpret_cast<uintptr_t>(q)) & 15) == 0;
    if (vectorized) {
        for (int64_t i = int64_t(tid) * 4; i < vocab; i += int64_t(blockDim.x) * 4) {
            const float4 p4 = *reinterpret_cast<const float4*>(probs + i);
            const float4 q4 = *reinterpret_cast<const float4*>(q + i);
            sampling_argmax_update(sampling_div_rn(p4.x, q4.x), int(i), best, best_index);
            sampling_argmax_update(sampling_div_rn(p4.y, q4.y), int(i + 1), best, best_index);
            sampling_argmax_update(sampling_div_rn(p4.z, q4.z), int(i + 2), best, best_index);
            sampling_argmax_update(sampling_div_rn(p4.w, q4.w), int(i + 3), best, best_index);
        }
    } else {
        for (int64_t i = tid; i < vocab; i += blockDim.x)
            sampling_argmax_update(sampling_div_rn(probs[i], q[i]), int(i), best, best_index);
    }
    sampling_argmax_warp(best, best_index);
    __shared__ float values[8];
    __shared__ int indices[8];
    if (lane == 0) {
        values[warp] = best;
        indices[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0) {
        best = lane < 8 ? values[lane] : -INFINITY;
        best_index = lane < 8 ? indices[lane] : 0x7fffffff;
        sampling_argmax_warp(best, best_index);
        if (lane == 0) out[blockIdx.x] = best_index;
    }
}

}  // namespace

torch::Tensor sampling_div_argmax_cuda(torch::Tensor probs, torch::Tensor q) {
    TORCH_CHECK(probs.is_cuda() && q.is_cuda(),
                "sampling_div_argmax_cuda expects CUDA tensors");
    TORCH_CHECK(probs.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat,
                "sampling_div_argmax_cuda expects FP32 tensors");
    TORCH_CHECK(probs.dim() == 2 && q.dim() == 2 && probs.sizes() == q.sizes() &&
                probs.device() == q.device() && probs.is_contiguous() && q.is_contiguous(),
                "sampling_div_argmax_cuda expects contiguous matching 2-D tensors on one device");
    TORCH_CHECK(probs.size(1) > 0 && probs.size(1) <= std::numeric_limits<int>::max() &&
                probs.size(0) <= std::numeric_limits<int>::max(),
                "sampling_div_argmax_cuda expects nonempty rows and dimensions fitting int32");
    c10::cuda::CUDAGuard guard(probs.device());
    auto out = torch::empty({probs.size(0), 1}, probs.options().dtype(at::kLong));
    if (probs.size(0) == 0) return out;
    sampling_div_argmax_fp32_kernel<<<probs.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        probs.data_ptr<float>(), q.data_ptr<float>(), out.data_ptr<int64_t>(), int(probs.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sampling_validate_and_mask_cuda(torch::Tensor probs) {
    TORCH_CHECK(probs.is_cuda() && probs.dim() == 2 && probs.is_contiguous(),
                "sampling_validate_and_mask_cuda expects contiguous 2-D CUDA probs");
    TORCH_CHECK(probs.dtype() == torch::kBFloat16 || probs.dtype() == torch::kFloat32,
                "sampling_validate_and_mask_cuda supports BF16 or FP32 probs");
    const int B = static_cast<int>(probs.size(0));
    const int V = static_cast<int>(probs.size(1));
    auto bad_rows = torch::empty({B}, torch::dtype(torch::kBool).device(probs.device()));
    if (B == 0 || V == 0) return bad_rows;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (probs.dtype() == torch::kBFloat16) {
        sampling_validate_and_mask_kernel<__nv_bfloat16><<<B, 512, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(probs.data_ptr()),
            bad_rows.data_ptr<bool>(), V);
    } else {
        sampling_validate_and_mask_kernel<float><<<B, 512, 0, stream>>>(
            probs.data_ptr<float>(),
            bad_rows.data_ptr<bool>(), V);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return bad_rows;
}

// ============================================================================
// Split-V 2-pass PDL fused argmax + temp-scale + softmax + validate/mask
// Replaces 4 full-vocab PyTorch passes (argmax, div, 1-CTA cunn_SoftMaxForward,
// validate_and_mask) with 64-CTA split-V passes.
// ============================================================================
namespace {

constexpr int kSplitVThreads = 256;
constexpr int kSplitVWarps = kSplitVThreads / 32;
constexpr int kSplitVMaxSplits = 64;

template <typename T>
__device__ __forceinline__ float splitv_load_f32(const T* ptr, int idx) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(ptr[idx]);
    } else {
        return static_cast<float>(ptr[idx]);
    }
}

template <typename T>
__device__ __forceinline__ float splitv_scale_logit(float raw, float temp) {
    float sc = raw / temp;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        // Match PyTorch `bf16_logits / bf16_temp` intermediate rounding.
        sc = __bfloat162float(__float2bfloat16(sc));
    }
    return sc;
}

template <typename T>
__global__ void __launch_bounds__(kSplitVThreads) sampling_splitv_pass1_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ temps,
    float* __restrict__ split_rmax,
    int64_t* __restrict__ split_ridx,
    float* __restrict__ split_smax,
    float* __restrict__ split_ssum,
    int B, int V, int S
) {
    const int row = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    if (row >= B) return;

    const float temp = temps[row];
    const int chunk = (V + S - 1) / S;
    const int start = split * chunk;
    const int end = min(start + chunk, V);
    const T* row_ptr = logits + static_cast<int64_t>(row) * V;

    float rmax = -INFINITY;
    int64_t ridx = start < end ? start : 0;
    float smax = -INFINITY;
    float ssum = 0.0f;

    for (int idx = start + tid; idx < end; idx += kSplitVThreads) {
        const float raw = splitv_load_f32<T>(row_ptr, idx);
        if (isnan(raw)) {
            if (!isnan(rmax) || idx < ridx) { rmax = raw; ridx = idx; }
        } else if (!isnan(rmax) && (raw > rmax || (raw == rmax && idx < ridx))) {
            rmax = raw; ridx = idx;
        }
        const float sc = splitv_scale_logit<T>(raw, temp);
        if (isnan(sc)) {
            smax = sc; ssum = sc;
        } else if (!isnan(smax)) {
            if (sc > smax) {
                ssum = ssum * expf(smax - sc) + 1.0f;
                smax = sc;
            } else if (!(sc == -INFINITY && smax == -INFINITY)) {
                ssum += expf(sc - smax);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, rmax, o);
        int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
        if (isnan(om)) {
            if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
        } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
            rmax = om; ridx = oi;
        }
        float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
        float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
        if (isnan(osmax) || isnan(ossum)) {
            smax = NAN; ssum = NAN;
        } else if (!isnan(smax)) {
            float m = fmaxf(smax, osmax);
            if (m == -INFINITY) {
                smax = -INFINITY; ssum = 0.0f;
            } else {
                ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                smax = m;
            }
        }
    }

    __shared__ float sh_rmax[kSplitVWarps];
    __shared__ int64_t sh_ridx[kSplitVWarps];
    __shared__ float sh_smax[kSplitVWarps];
    __shared__ float sh_ssum[kSplitVWarps];
    if (lid == 0) {
        sh_rmax[wid] = rmax;
        sh_ridx[wid] = ridx;
        sh_smax[wid] = smax;
        sh_ssum[wid] = ssum;
    }
    __syncthreads();
    if (wid == 0 && lid < kSplitVWarps) {
        rmax = sh_rmax[lid]; ridx = sh_ridx[lid];
        smax = sh_smax[lid]; ssum = sh_ssum[lid];
        #pragma unroll
        for (int o = kSplitVWarps / 2; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, rmax, o);
            int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
            if (isnan(om)) {
                if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
            } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
                rmax = om; ridx = oi;
            }
            float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
            float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
            if (isnan(osmax) || isnan(ossum)) {
                smax = NAN; ssum = NAN;
            } else if (!isnan(smax)) {
                float m = fmaxf(smax, osmax);
                if (m == -INFINITY) {
                    smax = -INFINITY; ssum = 0.0f;
                } else {
                    ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                    smax = m;
                }
            }
        }
        if (lid == 0) {
            const int out_i = row * S + split;
            split_rmax[out_i] = rmax;
            split_ridx[out_i] = ridx;
            split_smax[out_i] = smax;
            split_ssum[out_i] = ssum;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename T>
__global__ void __launch_bounds__(kSplitVThreads) sampling_splitv_pass2_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ split_rmax,
    const int64_t* __restrict__ split_ridx,
    const float* __restrict__ split_smax,
    const float* __restrict__ split_ssum,
    T* __restrict__ probs_out,
    int64_t* __restrict__ fallback_out,
    bool* __restrict__ bad_out,
    int B, int V, int S
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int row = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= B) return;

    __shared__ float g_smax;
    __shared__ float g_inv_ssum;
    __shared__ bool g_bad;

    if (tid < 32) {
        float rmax = -INFINITY;
        int64_t ridx = 0;
        float smax = -INFINITY;
        float ssum = 0.0f;
        const int base = row * S;
        for (int s = tid; s < S; s += 32) {
            float rm = split_rmax[base + s];
            int64_t ri = split_ridx[base + s];
            if (isnan(rm)) {
                if (!isnan(rmax) || ri < ridx) { rmax = rm; ridx = ri; }
            } else if (!isnan(rmax) && (rm > rmax || (rm == rmax && ri < ridx))) {
                rmax = rm; ridx = ri;
            }
            float sm = split_smax[base + s];
            float ss = split_ssum[base + s];
            if (isnan(sm) || isnan(ss)) {
                smax = NAN; ssum = NAN;
            } else if (!isnan(smax)) {
                float m = fmaxf(smax, sm);
                if (m == -INFINITY) {
                    smax = -INFINITY; ssum = 0.0f;
                } else {
                    ssum = ssum * expf(smax - m) + ss * expf(sm - m);
                    smax = m;
                }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, rmax, o);
            int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
            if (isnan(om)) {
                if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
            } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
                rmax = om; ridx = oi;
            }
            float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
            float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
            if (isnan(osmax) || isnan(ossum)) {
                smax = NAN; ssum = NAN;
            } else if (!isnan(smax)) {
                float m = fmaxf(smax, osmax);
                if (m == -INFINITY) {
                    smax = -INFINITY; ssum = 0.0f;
                } else {
                    ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                    smax = m;
                }
            }
        }
        if (tid == 0) {
            bool bad = isnan(smax) || isnan(ssum) || isinf(smax) || !(ssum > 1e-10f);
            g_smax = smax;
            g_inv_ssum = bad ? 0.0f : (1.0f / ssum);
            g_bad = bad;
            if (split == 0) {
                fallback_out[row] = ridx;
                bad_out[row] = bad;
            }
        }
    }
    __syncthreads();

    const int chunk = (V + S - 1) / S;
    const int start = split * chunk;
    const int end = min(start + chunk, V);
    const T* row_in = logits + static_cast<int64_t>(row) * V;
    T* row_out = probs_out + static_cast<int64_t>(row) * V;
    const float temp = temps[row];
    const float smax = g_smax;
    const float inv_s = g_inv_ssum;
    const bool bad = g_bad;

    if (bad) {
        T one;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) one = __float2bfloat16(1.0f);
        else one = static_cast<T>(1.0f);
        for (int idx = start + tid; idx < end; idx += kSplitVThreads) {
            row_out[idx] = one;
        }
    } else {
        for (int idx = start + tid; idx < end; idx += kSplitVThreads) {
            const float raw = splitv_load_f32<T>(row_in, idx);
            const float sc = splitv_scale_logit<T>(raw, temp);
            const float p = expf(sc - smax) * inv_s;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) row_out[idx] = __float2bfloat16(p);
            else row_out[idx] = static_cast<T>(p);
        }
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sampling_splitv_softmax_validate_cuda(torch::Tensor logits, torch::Tensor temps) {
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous(),
                "sampling_splitv_softmax_validate_cuda expects contiguous 2-D CUDA logits");
    TORCH_CHECK(logits.dtype() == torch::kBFloat16 || logits.dtype() == torch::kFloat32,
                "sampling_splitv_softmax_validate_cuda supports BF16 or FP32 logits");
    TORCH_CHECK(temps.is_cuda() && temps.dim() == 1 && temps.size(0) == logits.size(0),
                "sampling_splitv_softmax_validate_cuda expects 1-D CUDA temps matching batch");
    const int B = static_cast<int>(logits.size(0));
    const int V = static_cast<int>(logits.size(1));
    auto opts = logits.options();
    auto probs = torch::empty_like(logits);
    auto fallback = torch::empty({B, 1}, opts.dtype(torch::kLong));
    auto bad = torch::empty({B}, opts.dtype(torch::kBool));
    if (B == 0 || V == 0) {
        bad.fill_(true);
        fallback.zero_();
        return {probs, fallback, bad};
    }
    const int S = std::min(kSplitVMaxSplits, std::max(1, (V + 2047) / 2048));
    auto s_rmax = torch::empty({B, S}, opts.dtype(torch::kFloat));
    auto s_ridx = torch::empty({B, S}, opts.dtype(torch::kLong));
    auto s_smax = torch::empty({B, S}, opts.dtype(torch::kFloat));
    auto s_ssum = torch::empty({B, S}, opts.dtype(torch::kFloat));
    auto temps_f = (temps.dtype() == torch::kFloat && temps.is_contiguous())
        ? temps : temps.to(torch::kFloat).contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, B);
    cfg.blockDim = dim3(kSplitVThreads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (logits.dtype() == torch::kBFloat16) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_pass1_kernel<__nv_bfloat16>,
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
            temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(), B, V, S));
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_pass2_kernel<__nv_bfloat16>,
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
            temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(probs.data_ptr()),
            fallback.data_ptr<int64_t>(), bad.data_ptr<bool>(), B, V, S));
    } else {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_pass1_kernel<float>,
            logits.data_ptr<float>(), temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(), B, V, S));
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_pass2_kernel<float>,
            logits.data_ptr<float>(), temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            probs.data_ptr<float>(), fallback.data_ptr<int64_t>(),
            bad.data_ptr<bool>(), B, V, S));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {probs, fallback, bad};
}

// ============================================================================
// Vectorized Split-V PDL fused softmax + validate + exponential-race draw
// Eliminates probs HBM materialization, torch.div, q.argmax, and torch.where.
// Also provides a coalesced uint4 [G, B, C] -> [B, G*C] BF16 gather transpose.
// ============================================================================
namespace {

constexpr int kDrawThreads = 256;
constexpr int kDrawWarps = kDrawThreads / 32;
constexpr int kDrawMaxSplits = 32;

__device__ __forceinline__ void splitv_update_raw_and_softmax(
    float raw, int idx, float temp, bool is_bf16,
    float& rmax, int64_t& ridx, float& smax, float& ssum
) {
    if (isnan(raw)) {
        if (!isnan(rmax) || idx < ridx) { rmax = raw; ridx = idx; }
    } else if (!isnan(rmax) && (raw > rmax || (raw == rmax && idx < ridx))) {
        rmax = raw; ridx = idx;
    }
    float sc = sampling_div_rn(raw, temp);
    if (is_bf16) {
        sc = __bfloat162float(__float2bfloat16(sc));
    }
    if (isnan(sc)) {
        smax = sc; ssum = sc;
    } else if (!isnan(smax)) {
        if (sc > smax) {
            ssum = ssum * expf(smax - sc) + 1.0f;
            smax = sc;
        } else if (!(sc == -INFINITY && smax == -INFINITY)) {
            ssum += expf(sc - smax);
        }
    }
}

__device__ __forceinline__ float splitv_bf16_prob_ratio(
    float raw, float q_val, float temp, float smax, float inv_s
) {
    const float sc = __bfloat162float(__float2bfloat16(sampling_div_rn(raw, temp)));
    const float p = __bfloat162float(__float2bfloat16(expf(sc - smax) * inv_s));
    return __bfloat162float(__float2bfloat16(sampling_div_rn(p, q_val)));
}

template <typename T>
__global__ void __launch_bounds__(kDrawThreads) sampling_splitv_draw_pass1_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ temps,
    float* __restrict__ split_rmax,
    int64_t* __restrict__ split_ridx,
    float* __restrict__ split_smax,
    float* __restrict__ split_ssum,
    int B, int V, int S, int chunk
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int row = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    if (row >= B) return;

    const float temp = temps[row];
    const int start = split * chunk;
    const int end = min(start + chunk, V);
    const T* row_ptr = logits + static_cast<int64_t>(row) * V;

    float rmax = -INFINITY;
    int64_t ridx = start < end ? start : 0;
    float smax = -INFINITY;
    float ssum = 0.0f;

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const bool vec8 = ((start & 7) == 0) && ((end & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        if (vec8) {
            const int v_start = start >> 3;
            const int v_end = end >> 3;
            const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr);
            for (int vi = v_start + tid; vi < v_end; vi += kDrawThreads) {
                const uint4 pack = vptr[vi];
                const int base_idx = vi << 3;
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pack.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pack.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pack.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pack.w));
                splitv_update_raw_and_softmax(f0.x, base_idx + 0, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f0.y, base_idx + 1, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f1.x, base_idx + 2, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f1.y, base_idx + 3, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f2.x, base_idx + 4, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f2.y, base_idx + 5, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f3.x, base_idx + 6, temp, true, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(f3.y, base_idx + 7, temp, true, rmax, ridx, smax, ssum);
            }
        } else {
            for (int idx = start + tid; idx < end; idx += kDrawThreads) {
                splitv_update_raw_and_softmax(
                    __bfloat162float(row_ptr[idx]), idx, temp, true, rmax, ridx, smax, ssum);
            }
        }
    } else {
        const bool vec4 = ((start & 3) == 0) && ((end & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        if (vec4) {
            const int v_start = start >> 2;
            const int v_end = end >> 2;
            const float4* vptr = reinterpret_cast<const float4*>(row_ptr);
            for (int vi = v_start + tid; vi < v_end; vi += kDrawThreads) {
                const float4 pack = vptr[vi];
                const int base_idx = vi << 2;
                splitv_update_raw_and_softmax(pack.x, base_idx + 0, temp, false, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(pack.y, base_idx + 1, temp, false, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(pack.z, base_idx + 2, temp, false, rmax, ridx, smax, ssum);
                splitv_update_raw_and_softmax(pack.w, base_idx + 3, temp, false, rmax, ridx, smax, ssum);
            }
        } else {
            for (int idx = start + tid; idx < end; idx += kDrawThreads) {
                splitv_update_raw_and_softmax(
                    static_cast<float>(row_ptr[idx]), idx, temp, false, rmax, ridx, smax, ssum);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, rmax, o);
        int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
        if (isnan(om)) {
            if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
        } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
            rmax = om; ridx = oi;
        }
        float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
        float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
        if (isnan(osmax) || isnan(ossum)) {
            smax = NAN; ssum = NAN;
        } else if (!isnan(smax)) {
            float m = fmaxf(smax, osmax);
            if (m == -INFINITY) {
                smax = -INFINITY; ssum = 0.0f;
            } else {
                ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                smax = m;
            }
        }
    }

    __shared__ float sh_rmax[kDrawWarps];
    __shared__ int64_t sh_ridx[kDrawWarps];
    __shared__ float sh_smax[kDrawWarps];
    __shared__ float sh_ssum[kDrawWarps];
    if (lid == 0) {
        sh_rmax[wid] = rmax;
        sh_ridx[wid] = ridx;
        sh_smax[wid] = smax;
        sh_ssum[wid] = ssum;
    }
    __syncthreads();
    if (wid == 0 && lid < kDrawWarps) {
        rmax = sh_rmax[lid]; ridx = sh_ridx[lid];
        smax = sh_smax[lid]; ssum = sh_ssum[lid];
        #pragma unroll
        for (int o = kDrawWarps / 2; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, rmax, o);
            int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
            if (isnan(om)) {
                if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
            } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
                rmax = om; ridx = oi;
            }
            float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
            float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
            if (isnan(osmax) || isnan(ossum)) {
                smax = NAN; ssum = NAN;
            } else if (!isnan(smax)) {
                float m = fmaxf(smax, osmax);
                if (m == -INFINITY) {
                    smax = -INFINITY; ssum = 0.0f;
                } else {
                    ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                    smax = m;
                }
            }
        }
        if (lid == 0) {
            const int out_i = row * S + split;
            split_rmax[out_i] = rmax;
            split_ridx[out_i] = ridx;
            split_smax[out_i] = smax;
            split_ssum[out_i] = ssum;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename T>
__global__ void __launch_bounds__(kDrawThreads) sampling_splitv_draw_pass2_kernel(
    const T* __restrict__ logits,
    const T* __restrict__ q,
    const float* __restrict__ temps,
    const float* __restrict__ split_rmax,
    const int64_t* __restrict__ split_ridx,
    const float* __restrict__ split_smax,
    const float* __restrict__ split_ssum,
    float* __restrict__ split_best_v,
    int* __restrict__ split_best_i,
    int64_t* __restrict__ sampled_out,
    bool* __restrict__ bad_out,
    int B, int V, int S, int chunk
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int row = blockIdx.y;
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    if (row >= B) return;

    __shared__ float g_smax;
    __shared__ float g_inv_ssum;
    __shared__ bool g_bad;

    if (tid < 32) {
        float rmax = -INFINITY;
        int64_t ridx = 0;
        float smax = -INFINITY;
        float ssum = 0.0f;
        const int base = row * S;
        if (tid < S) {
            rmax = split_rmax[base + tid];
            ridx = split_ridx[base + tid];
            smax = split_smax[base + tid];
            ssum = split_ssum[base + tid];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, rmax, o);
            int64_t oi = __shfl_xor_sync(0xffffffffu, ridx, o);
            if (isnan(om)) {
                if (!isnan(rmax) || oi < ridx) { rmax = om; ridx = oi; }
            } else if (!isnan(rmax) && (om > rmax || (om == rmax && oi < ridx))) {
                rmax = om; ridx = oi;
            }
            float osmax = __shfl_xor_sync(0xffffffffu, smax, o);
            float ossum = __shfl_xor_sync(0xffffffffu, ssum, o);
            if (isnan(osmax) || isnan(ossum)) {
                smax = NAN; ssum = NAN;
            } else if (!isnan(smax)) {
                float m = fmaxf(smax, osmax);
                if (m == -INFINITY) {
                    smax = -INFINITY; ssum = 0.0f;
                } else {
                    ssum = ssum * expf(smax - m) + ossum * expf(osmax - m);
                    smax = m;
                }
            }
        }
        if (tid == 0) {
            bool bad = isnan(smax) || isnan(ssum) || isinf(smax) || !(ssum > 1e-10f);
            g_smax = smax;
            g_inv_ssum = bad ? 0.0f : sampling_div_rn(1.0f, ssum);
            g_bad = bad;
            if (split == 0) {
                bad_out[row] = bad;
                if (bad) {
                    sampled_out[row] = ridx;
                }
            }
        }
    }
    __syncthreads();

    if (g_bad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    const int start = split * chunk;
    const int end = min(start + chunk, V);
    const T* row_in = logits + static_cast<int64_t>(row) * V;
    const T* row_q = q + static_cast<int64_t>(row) * V;
    const float temp = temps[row];
    const float smax = g_smax;
    const float inv_s = g_inv_ssum;

    float best = -INFINITY;
    int best_idx = 0x7fffffff;

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const bool vec8 = ((start & 7) == 0) && ((end & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(row_in) | reinterpret_cast<uintptr_t>(row_q)) & 15u) == 0u);
        if (vec8) {
            const int v_start = start >> 3;
            const int v_end = end >> 3;
            const uint4* lptr = reinterpret_cast<const uint4*>(row_in);
            const uint4* qptr = reinterpret_cast<const uint4*>(row_q);
            for (int vi = v_start + tid; vi < v_end; vi += kDrawThreads) {
                const uint4 lp = lptr[vi];
                const uint4 qp = qptr[vi];
                const int base_idx = vi << 3;
                const float2 l0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lp.x));
                const float2 l1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lp.y));
                const float2 l2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lp.z));
                const float2 l3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lp.w));
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.y));
                const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.z));
                const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qp.w));
                sampling_argmax_update(splitv_bf16_prob_ratio(l0.x, q0.x, temp, smax, inv_s), base_idx + 0, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l0.y, q0.y, temp, smax, inv_s), base_idx + 1, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l1.x, q1.x, temp, smax, inv_s), base_idx + 2, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l1.y, q1.y, temp, smax, inv_s), base_idx + 3, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l2.x, q2.x, temp, smax, inv_s), base_idx + 4, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l2.y, q2.y, temp, smax, inv_s), base_idx + 5, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l3.x, q3.x, temp, smax, inv_s), base_idx + 6, best, best_idx);
                sampling_argmax_update(splitv_bf16_prob_ratio(l3.y, q3.y, temp, smax, inv_s), base_idx + 7, best, best_idx);
            }
        } else {
            for (int idx = start + tid; idx < end; idx += kDrawThreads) {
                const float raw = __bfloat162float(row_in[idx]);
                const float q_val = __bfloat162float(row_q[idx]);
                sampling_argmax_update(splitv_bf16_prob_ratio(raw, q_val, temp, smax, inv_s), idx, best, best_idx);
            }
        }
    } else {
        const bool vec4 = ((start & 3) == 0) && ((end & 3) == 0) &&
            (((reinterpret_cast<uintptr_t>(row_in) | reinterpret_cast<uintptr_t>(row_q)) & 15u) == 0u);
        if (vec4) {
            const int v_start = start >> 2;
            const int v_end = end >> 2;
            const float4* lptr = reinterpret_cast<const float4*>(row_in);
            const float4* qptr = reinterpret_cast<const float4*>(row_q);
            for (int vi = v_start + tid; vi < v_end; vi += kDrawThreads) {
                const float4 lp = lptr[vi];
                const float4 qp = qptr[vi];
                const int base_idx = vi << 2;
                sampling_argmax_update(sampling_div_rn(expf(sampling_div_rn(lp.x, temp) - smax) * inv_s, qp.x), base_idx + 0, best, best_idx);
                sampling_argmax_update(sampling_div_rn(expf(sampling_div_rn(lp.y, temp) - smax) * inv_s, qp.y), base_idx + 1, best, best_idx);
                sampling_argmax_update(sampling_div_rn(expf(sampling_div_rn(lp.z, temp) - smax) * inv_s, qp.z), base_idx + 2, best, best_idx);
                sampling_argmax_update(sampling_div_rn(expf(sampling_div_rn(lp.w, temp) - smax) * inv_s, qp.w), base_idx + 3, best, best_idx);
            }
        } else {
            for (int idx = start + tid; idx < end; idx += kDrawThreads) {
                const float sc = sampling_div_rn(static_cast<float>(row_in[idx]), temp);
                const float p = expf(sc - smax) * inv_s;
                sampling_argmax_update(sampling_div_rn(p, static_cast<float>(row_q[idx])), idx, best, best_idx);
            }
        }
    }

    sampling_argmax_warp(best, best_idx);
    __shared__ float sh_best_v[kDrawWarps];
    __shared__ int sh_best_i[kDrawWarps];
    if (lid == 0) {
        sh_best_v[wid] = best;
        sh_best_i[wid] = best_idx;
    }
    __syncthreads();
    if (wid == 0) {
        best = lid < kDrawWarps ? sh_best_v[lid] : -INFINITY;
        best_idx = lid < kDrawWarps ? sh_best_i[lid] : 0x7fffffff;
        sampling_argmax_warp(best, best_idx);
        if (lid == 0) {
            if (S == 1) {
                sampled_out[row] = best_idx;
            } else {
                const int out_i = row * S + split;
                split_best_v[out_i] = best;
                split_best_i[out_i] = best_idx;
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void __launch_bounds__(32) sampling_splitv_draw_reduce_kernel(
    const float* __restrict__ split_best_v,
    const int* __restrict__ split_best_i,
    const bool* __restrict__ bad_out,
    int64_t* __restrict__ sampled_out,
    int B, int S
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int row = blockIdx.x;
    const int lid = threadIdx.x;
    if (row >= B || bad_out[row]) return;
    const int base = row * S;
    float best = lid < S ? split_best_v[base + lid] : -INFINITY;
    int best_idx = lid < S ? split_best_i[base + lid] : 0x7fffffff;
    sampling_argmax_warp(best, best_idx);
    if (lid == 0) {
        sampled_out[row] = best_idx;
    }
}

__global__ void __launch_bounds__(256) assemble_gathered_logits_bf16_kernel(
    const uint4* __restrict__ gathered,
    uint4* __restrict__ out,
    int G, int B, int C_vec, int tiles_per_rank
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int b = blockIdx.y;
    const int g = blockIdx.x / tiles_per_rank;
    const int tile = blockIdx.x % tiles_per_rank;
    if (b >= B || g >= G) return;

    const int chunk = (C_vec + tiles_per_rank - 1) / tiles_per_rank;
    const int start = tile * chunk;
    const int end = min(start + chunk, C_vec);

    const uint4* src = gathered + (static_cast<int64_t>(g) * B + b) * C_vec;
    uint4* dst = out + (static_cast<int64_t>(b) * G + g) * C_vec;
    for (int i = start + threadIdx.x; i < end; i += 256) {
        dst[i] = src[i];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor>
sampling_splitv_softmax_draw_cuda(torch::Tensor logits, torch::Tensor temps, torch::Tensor q) {
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous(),
                "sampling_splitv_softmax_draw_cuda expects contiguous 2-D CUDA logits");
    TORCH_CHECK(logits.dtype() == torch::kBFloat16 || logits.dtype() == torch::kFloat32,
                "sampling_splitv_softmax_draw_cuda supports BF16 or FP32 logits");
    TORCH_CHECK(q.is_cuda() && q.dim() == 2 && q.is_contiguous() &&
                q.sizes() == logits.sizes() && q.dtype() == logits.dtype() &&
                q.device() == logits.device(),
                "sampling_splitv_softmax_draw_cuda expects contiguous q matching logits");
    TORCH_CHECK(temps.is_cuda() && temps.dim() == 1 && temps.size(0) == logits.size(0) &&
                temps.device() == logits.device(),
                "sampling_splitv_softmax_draw_cuda expects 1-D CUDA temps matching batch");
    c10::cuda::CUDAGuard guard(logits.device());
    const int B = static_cast<int>(logits.size(0));
    const int V = static_cast<int>(logits.size(1));
    auto opts = logits.options();
    auto sampled = torch::empty({B, 1}, opts.dtype(torch::kLong));
    auto bad = torch::empty({B}, opts.dtype(torch::kBool));
    if (B == 0 || V == 0) {
        bad.fill_(true);
        sampled.zero_();
        return {sampled, bad};
    }
    const int max_s_by_v = std::max(1, (V + 4095) / 4096);
    const int target_s = std::max(1, (1024 + B - 1) / B);
    const int S = std::min({kDrawMaxSplits, max_s_by_v, target_s});
    const int chunk = (((V + S - 1) / S) + 7) & ~7;
    const int actual_S = std::max(1, (V + chunk - 1) / chunk);

    auto s_rmax = torch::empty({B, actual_S}, opts.dtype(torch::kFloat));
    auto s_ridx = torch::empty({B, actual_S}, opts.dtype(torch::kLong));
    auto s_smax = torch::empty({B, actual_S}, opts.dtype(torch::kFloat));
    auto s_ssum = torch::empty({B, actual_S}, opts.dtype(torch::kFloat));
    auto s_best_v = actual_S > 1 ? torch::empty({B, actual_S}, opts.dtype(torch::kFloat)) : torch::empty({0}, opts.dtype(torch::kFloat));
    auto s_best_i = actual_S > 1 ? torch::empty({B, actual_S}, opts.dtype(torch::kInt32)) : torch::empty({0}, opts.dtype(torch::kInt32));
    auto temps_f = (temps.dtype() == torch::kFloat && temps.is_contiguous())
        ? temps : temps.to(torch::kFloat).contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(actual_S, B);
    cfg.blockDim = dim3(kDrawThreads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (logits.dtype() == torch::kBFloat16) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_draw_pass1_kernel<__nv_bfloat16>,
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
            temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            B, V, actual_S, chunk));
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_draw_pass2_kernel<__nv_bfloat16>,
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            actual_S > 1 ? s_best_v.data_ptr<float>() : nullptr,
            actual_S > 1 ? s_best_i.data_ptr<int>() : nullptr,
            sampled.data_ptr<int64_t>(), bad.data_ptr<bool>(),
            B, V, actual_S, chunk));
    } else {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_draw_pass1_kernel<float>,
            logits.data_ptr<float>(), temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            B, V, actual_S, chunk));
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, sampling_splitv_draw_pass2_kernel<float>,
            logits.data_ptr<float>(), q.data_ptr<float>(),
            temps_f.data_ptr<float>(),
            s_rmax.data_ptr<float>(), s_ridx.data_ptr<int64_t>(),
            s_smax.data_ptr<float>(), s_ssum.data_ptr<float>(),
            actual_S > 1 ? s_best_v.data_ptr<float>() : nullptr,
            actual_S > 1 ? s_best_i.data_ptr<int>() : nullptr,
            sampled.data_ptr<int64_t>(), bad.data_ptr<bool>(),
            B, V, actual_S, chunk));
    }
    if (actual_S > 1) {
        cudaLaunchConfig_t rcfg = {};
        rcfg.gridDim = dim3(B);
        rcfg.blockDim = dim3(32);
        rcfg.stream = stream;
        rcfg.attrs = attr;
        rcfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &rcfg, sampling_splitv_draw_reduce_kernel,
            s_best_v.data_ptr<float>(), s_best_i.data_ptr<int>(),
            bad.data_ptr<bool>(), sampled.data_ptr<int64_t>(),
            B, actual_S));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sampled, bad};
}

torch::Tensor assemble_gathered_logits_bf16_cuda(torch::Tensor gathered) {
    TORCH_CHECK(gathered.is_cuda() && gathered.dtype() == torch::kBFloat16 &&
                gathered.dim() == 3 && gathered.is_contiguous(),
                "assemble_gathered_logits_bf16_cuda expects contiguous 3-D CUDA BF16 [G, B, C]");
    const int G = static_cast<int>(gathered.size(0));
    const int B = static_cast<int>(gathered.size(1));
    const int C = static_cast<int>(gathered.size(2));
    TORCH_CHECK((C & 7) == 0 && (reinterpret_cast<uintptr_t>(gathered.data_ptr()) & 15u) == 0u,
                "assemble_gathered_logits_bf16_cuda requires C divisible by 8 and 16-byte alignment");
    c10::cuda::CUDAGuard guard(gathered.device());
    auto out = torch::empty({B, static_cast<int64_t>(G) * C}, gathered.options());
    if (G == 0 || B == 0 || C == 0) return out;

    const int C_vec = C >> 3;
    const int tiles_per_rank = std::min(4, std::max(1, (C_vec + 1023) / 1024));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G * tiles_per_rank, B);
    cfg.blockDim = dim3(256);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, assemble_gathered_logits_bf16_kernel,
        reinterpret_cast<const uint4*>(gathered.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        G, B, C_vec, tiles_per_rank));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
