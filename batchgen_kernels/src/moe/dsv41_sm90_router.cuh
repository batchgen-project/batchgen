#pragma once

// SM90 small-batch gate projection and stable expert selection for Marlin.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <type_traits>

namespace dsv41_router {

using BF = __nv_bfloat16;

__device__ __forceinline__ float add(float a, float b) {
    float c;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

template<class T>
__device__ __forceinline__ void load8(const T* p, int64_t stride, float (&out)[8]) {
    if (stride == 1 && !(reinterpret_cast<uintptr_t>(p) & 15)) {
        if constexpr (std::is_same_v<T, float>) {
            float4 lo = reinterpret_cast<const float4*>(p)[0];
            float4 hi = reinterpret_cast<const float4*>(p)[1];
            memcpy(out, &lo, sizeof(lo));
            memcpy(out + 4, &hi, sizeof(hi));
        } else {
            uint4 packed = *reinterpret_cast<const uint4*>(p);
            BF vals[8];
            memcpy(vals, &packed, sizeof(packed));
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(vals[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (std::is_same_v<T, float>) out[i] = p[i * stride];
            else out[i] = __bfloat162float(p[i * stride]);
        }
    }
}

// A warp owns one expert. A final 128 elements use just the first 16 lanes.
template<class T, int B>
__global__ void project(const BF* x, const T* gate, float* partials,
                        int rows, int experts, int64_t hidden, int64_t sm, int64_t sk) {
    int expert = blockIdx.x * 4 + threadIdx.x / 32;
    if (expert >= experts) return;
    int lane = threadIdx.x % 32;
    int first = blockIdx.y * B;
    int64_t width = hidden / gridDim.z;
    int64_t begin = blockIdx.z * width;
    float acc[B] = {};
    for (int64_t k = begin + lane * 8; k < begin + width; k += 256) {
        float w[8];
        load8(gate + expert * hidden + k, 1, w);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (first + b < rows) {
                float v[8];
                load8(x + (first + b) * sm + k * sk, sk, v);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(acc[b]) : "f"(v[i]), "f"(w[i]));
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            acc[b] = add(acc[b], __shfl_down_sync(0xffffffff, acc[b], d));
        if (!lane && first + b < rows)
            partials[(blockIdx.z * rows + first + b) * experts + expert] = acc[b];
    }
}

struct Candidate {
    float rank;
    int id;
};

__device__ __forceinline__ Candidate best(Candidate a, Candidate b) {
    if (a.id == 512) return b;
    if (b.id == 512) return a;
    return (b.rank > a.rank || (b.rank == a.rank && b.id < a.id)) ? b : a;
}

__device__ __forceinline__ Candidate warp_best(Candidate a) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        Candidate b{__shfl_down_sync(0xffffffff, a.rank, d),
                    __shfl_down_sync(0xffffffff, a.id, d)};
        a = best(a, b);
    }
    return a;
}

__device__ __forceinline__ float score(float x) {
    // Preserve exp's subnormal tail across --use_fast_math. In this range
    // log1p(exp(x)) rounds to exp(x) at FP32 precision.
    float soft = x;
    if (x < -80.f) {
        double v = exp(double(x));
        asm("cvt.rn.f32.f64 %0, %1;" : "=f"(soft) : "d"(v));
    } else if (x <= 20.f) {
        soft = log1pf(expf(x));
    }
    float result;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(result) : "f"(soft));
    return result;
}

// Each CTA shares one activation tile across four expert warps. Even the
// last, incomplete expert group must participate in both tile barriers.
template<int B>
__global__ void project_smallm_bf16(const BF* __restrict__ x, const BF* __restrict__ gate,
                                    float* __restrict__ partials, int rows, int experts,
                                    int64_t hidden) {
    __shared__ __align__(16) BF sh_x[B][256];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int expert = blockIdx.x * 4 + warp;
    const int64_t tiles = hidden / 256;
    const int64_t first = tiles * blockIdx.z / gridDim.z;
    const int64_t end = tiles * (blockIdx.z + 1) / gridDim.z;
    float acc[B] = {};
    for (int64_t tile = first; tile < end; ++tile) {
        const int64_t k = tile * 256 + lane * 8;
        float w[8];
        if (expert < experts) load8(gate + expert * hidden + k, 1, w);
        #pragma unroll
        for (int b = warp; b < B; b += 4) {
            if (b < rows) {
                const BF* src = x + b * hidden + k;
                BF* dst = &sh_x[b][lane * 8];
                if (!(reinterpret_cast<uintptr_t>(src) & 15)) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = src[i];
                }
            }
        }
        __syncthreads();
        if (expert < experts) {
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b < rows) {
                    uint4 packed = *reinterpret_cast<const uint4*>(&sh_x[b][lane * 8]);
                    BF v[8];
                    memcpy(v, &packed, sizeof(packed));
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        asm("fma.rn.f32 %0, %1, %2, %0;"
                            : "+f"(acc[b]) : "f"(__bfloat162float(v[i])), "f"(w[i]));
                }
            }
        }
        if (tile + 1 < end) __syncthreads();
    }
    if (expert >= experts) return;
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            acc[b] = add(acc[b], __shfl_down_sync(0xffffffffu, acc[b], d));
        if (!lane && b < rows)
            partials[(blockIdx.z * rows + b) * experts + expert] = acc[b];
    }
}

template<class LogitT, class Id>
__global__ void select_routes_warp(const LogitT* logits, const float* bias, const bool* image,
                                   const float* vision, Id* ids, float* weights, int experts,
                                   int k, float scale, int64_t start, int64_t size,
                                   int64_t foreign, bool mask) {
    int row = blockIdx.x, lane = threadIdx.x;
    const float* offset = image && image[row] ? vision : bias;
    const Candidate invalid{-CUDART_INF_F, 512};
    float scores[16] = {};
    Candidate cand[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + i * 32;
        cand[i] = invalid;
        if (e < experts) {
            float raw;
            if constexpr (std::is_same_v<LogitT, BF>) raw = __bfloat162float(logits[row * experts + e]);
            else raw = logits[row * experts + e];
            scores[i] = score(raw);
            cand[i] = {add(scores[i], offset[e]), e};
        }
    }

    // Lane n retains winner n. Keep all array indices static for register allocation.
    int id = 512;
    float w = 0.f, sum = 0.f;
    for (int n = 0; n < k; ++n) {
        Candidate c = cand[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) c = best(c, cand[i]);
        c = warp_best(c);
        int winner = __shfl_sync(0xffffffff, c.id, 0);
        float value = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (cand[i].id == winner) {
                value = scores[i];
                cand[i] = invalid;
            }
        }
        value = __shfl_sync(0xffffffff, value, winner & 31);
        sum = add(sum, value);
        if (lane == n) {
            id = winner;
            w = value;
        }
    }
    int dst = row * k;
    for (int i = 0; i < k; ++i)
        dst += __shfl_sync(0xffffffff, id, i) < id;
    if (lane < k) {
        if (k > 1)
            asm("div.rn.f32 %0, %1, %2;" : "=f"(w) : "f"(w), "f"(add(sum, 1.e-20f)));
        int64_t local = mask ? id - start : id;
        bool owned = !mask || (local >= 0 && local < size);
        ids[dst] = owned ? local : foreign;
        weights[dst] = owned ? w * scale : 0.f;
    }
}

template<class Id>
__global__ void select_routes(const float* partials, const float* bias, const bool* image,
                              const float* vision, Id* ids, float* weights, int experts,
                              int splits, int k, float scale, int64_t start, int64_t size,
                              int64_t foreign, bool mask) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    const float* offset = image && image[row] ? vision : bias;
    const Candidate invalid{-CUDART_INF_F, 512};
    __shared__ Candidate winners[4];
    __shared__ float scores[512];
    __shared__ int chosen[8];
    Candidate candidates[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = tid + i * 128;
        candidates[i] = invalid;
        if (e < experts) {
            float x = 0;
            for (int s = 0; s < splits; ++s)
                x = add(x, partials[(s * gridDim.x + row) * experts + e]);
            float value = score(x);
            scores[e] = value;
            candidates[i] = {add(value, offset[e]), e};
        }
    }
    for (int n = 0; n < k; ++n) {
        Candidate c = invalid;
        #pragma unroll
        for (int i = 0; i < 4; ++i) c = best(c, candidates[i]);
        c = warp_best(c);
        if (!lane) winners[tid / 32] = c;
        __syncthreads();
        if (!tid) {
            Candidate left = best(winners[0], winners[1]);
            Candidate right = best(winners[2], winners[3]);
            chosen[n] = best(left, right).id;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (candidates[i].id == chosen[n]) candidates[i] = invalid;
    }
    if (tid < k) {
        int id = chosen[tid];
        int dst = row * k;
        float sum = 0;
        for (int i = 0; i < k; ++i) {
            dst += chosen[i] < id;
            sum = add(sum, scores[chosen[i]]);
        }
        float w = scores[id];
        if (k > 1)
            asm("div.rn.f32 %0, %1, %2;" : "=f"(w) : "f"(w), "f"(add(sum, 1.e-20f)));
        int64_t local = mask ? id - start : id;
        bool owned = !mask || (local >= 0 && local < size);
        ids[dst] = owned ? local : foreign;
        weights[dst] = owned ? w * scale : 0.f;
    }
}

template<class T, int B>
void launch(const at::Tensor& x, const at::Tensor& gate, at::Tensor& partials,
            cudaStream_t stream) {
    int rows = x.size(0), experts = gate.size(0);
    dim3 grid((experts + 3) / 4, (rows + B - 1) / B, partials.size(0));
    project<T, B><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const BF*>(x.data_ptr()), reinterpret_cast<const T*>(gate.data_ptr()),
        partials.data_ptr<float>(), rows, experts, x.size(1), x.stride(0), x.stride(1));
}

}  // namespace dsv41_router

inline std::tuple<at::Tensor, at::Tensor> dsv41_sm90_router_linear(
    const at::Tensor& x, const at::Tensor& gate_weight, const at::Tensor& bias,
    const std::optional<at::Tensor>& image_mask, const std::optional<at::Tensor>& vision_bias,
    int64_t top_k, double route_scale, int64_t ep_start, int64_t ep_size,
    int64_t foreign_id, bool mask_ep, at::ScalarType ids_dtype) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                x.size(0) >= 1 && x.size(0) <= 128 && x.size(1) > 0 && x.size(1) % 128 == 0,
                "expected CUDA BF16 x[1..128, positive multiple of 128]");
    TORCH_CHECK(gate_weight.device() == x.device() && gate_weight.is_contiguous() &&
                (gate_weight.scalar_type() == at::kFloat || gate_weight.scalar_type() == at::kBFloat16) &&
                gate_weight.dim() == 2 && gate_weight.size(1) == x.size(1) &&
                gate_weight.size(0) >= 1 && gate_weight.size(0) <= 512,
                "expected contiguous FP32/BF16 gate_weight[1..512, hidden]");
    int rows = x.size(0), experts = gate_weight.size(0);
    auto vector_ok = [&](const at::Tensor& t, int len, at::ScalarType dtype) {
        return t.device() == x.device() && t.is_contiguous() && t.dim() == 1 &&
               t.size(0) == len && t.scalar_type() == dtype;
    };
    TORCH_CHECK(vector_ok(bias, experts, at::kFloat), "expected FP32 bias[experts]");
    TORCH_CHECK(image_mask.has_value() == vision_bias.has_value() &&
                (!image_mask || (vector_ok(*image_mask, rows, at::kBool) &&
                                 vector_ok(*vision_bias, experts, at::kFloat))),
                "expected paired bool image_mask[rows] and FP32 vision_bias[experts]");
    TORCH_CHECK(top_k >= 1 && top_k <= 8 && top_k <= experts, "invalid top_k");
    TORCH_CHECK(!mask_ep || (ep_start >= 0 && ep_size > 0), "invalid EP range");
    TORCH_CHECK(ids_dtype == at::kInt || ids_dtype == at::kLong, "expected int32/int64 ids");

    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int splits = 1;
    at::Tensor logits;
    if (gate_weight.scalar_type() == at::kBFloat16 && rows <= 16 &&
        x.is_contiguous() && x.size(1) % 256 == 0) {
        const int groups = (experts + 3) / 4;
        const int64_t tiles = x.size(1) / 256;
        splits = 4;
        while (groups * splits < 132 && splits < 16) splits *= 2;
        if (tiles < splits) splits = static_cast<int>(tiles);
        logits = at::empty({splits, rows, experts}, bias.options());
        dim3 grid(groups, 1, splits);
        auto launch_small = [&](auto tag) {
            constexpr int B = decltype(tag)::value;
            dsv41_router::project_smallm_bf16<B><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const dsv41_router::BF*>(x.data_ptr()),
                reinterpret_cast<const dsv41_router::BF*>(gate_weight.data_ptr()),
                logits.data_ptr<float>(), rows, experts, x.size(1));
        };
        if (rows == 1) launch_small(std::integral_constant<int, 1>{});
        else if (rows == 2) launch_small(std::integral_constant<int, 2>{});
        else if (rows <= 4) launch_small(std::integral_constant<int, 4>{});
        else if (rows <= 8) launch_small(std::integral_constant<int, 8>{});
        else launch_small(std::integral_constant<int, 16>{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (gate_weight.scalar_type() == at::kBFloat16 && x.stride(1) == 1 && x.stride(0) >= x.size(1)) {
        logits = at::empty({rows, experts}, bias.options());
        // Column-major view of the row-major result: logits.T = gate_weight @ x.T.
        int hidden = x.size(1);
        float alpha = 1.f, beta = 0.f;
        cublasStatus_t status = cublasGemmEx(
            at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
            experts, rows, hidden, &alpha,
            gate_weight.data_ptr(), CUDA_R_16BF, hidden,
            x.data_ptr(), CUDA_R_16BF, x.stride(0), &beta,
            logits.data_ptr<float>(), CUDA_R_32F, experts,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in dsv41_sm90_router_linear");
    } else {
        int tile = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
        int blocks = ((rows + tile - 1) / tile) * ((experts + 3) / 4);
        while (blocks * splits < 132 && splits < 16 && x.size(1) % (256 * splits) == 0)
            splits *= 2;
        logits = at::empty({splits, rows, experts}, bias.options());
        auto project = [&](auto tag) {
            using T = decltype(tag);
            using dsv41_router::launch;
            switch (tile) {
                case 1: launch<T, 1>(x, gate_weight, logits, stream); break;
                case 2: launch<T, 2>(x, gate_weight, logits, stream); break;
                case 4: launch<T, 4>(x, gate_weight, logits, stream); break;
                default: launch<T, 8>(x, gate_weight, logits, stream); break;
            }
        };
        if (gate_weight.scalar_type() == at::kFloat) project(0.f);
        else project(dsv41_router::BF{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto ids = at::empty({rows, top_k}, x.options().dtype(ids_dtype));
    auto weights = at::empty({rows, top_k}, bias.options());
    auto select = [&](auto* out) {
        const bool* image = image_mask ? image_mask->data_ptr<bool>() : nullptr;
        const float* vision = vision_bias ? vision_bias->data_ptr<float>() : nullptr;
        dsv41_router::select_routes<<<rows, 128, 0, stream>>>(
            logits.data_ptr<float>(), bias.data_ptr<float>(), image, vision,
            out, weights.data_ptr<float>(), experts, splits, top_k, route_scale,
            ep_start, ep_size, foreign_id, mask_ep);
    };
    if (ids_dtype == at::kInt) select(ids.data_ptr<int32_t>());
    else select(ids.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, weights};
}

inline std::tuple<at::Tensor, at::Tensor> dsv41_sm90_router_select(
    const at::Tensor& logits, const at::Tensor& bias,
    const std::optional<at::Tensor>& image_mask, const std::optional<at::Tensor>& vision_bias,
    int64_t top_k, double route_scale, int64_t ep_start, int64_t ep_size,
    int64_t foreign_id, bool mask_ep, at::ScalarType ids_dtype) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2 &&
                (logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16) &&
                logits.size(0) >= 1 && logits.size(0) <= 128 &&
                logits.size(1) >= 1 && logits.size(1) <= 512,
                "expected contiguous CUDA FP32/BF16 logits[1..128, 1..512]");
    int rows = logits.size(0), experts = logits.size(1);
    auto vector_ok = [&](const at::Tensor& t, int len, at::ScalarType dtype) {
        return t.device() == logits.device() && t.is_contiguous() && t.dim() == 1 &&
               t.size(0) == len && t.scalar_type() == dtype;
    };
    TORCH_CHECK(vector_ok(bias, experts, at::kFloat), "expected FP32 bias[experts]");
    TORCH_CHECK(image_mask.has_value() == vision_bias.has_value() &&
                (!image_mask || (vector_ok(*image_mask, rows, at::kBool) &&
                                 vector_ok(*vision_bias, experts, at::kFloat))),
                "expected paired bool image_mask[rows] and FP32 vision_bias[experts]");
    TORCH_CHECK(top_k >= 1 && top_k <= 8 && top_k <= experts, "invalid top_k");
    TORCH_CHECK(!mask_ep || (ep_start >= 0 && ep_size > 0), "invalid EP range");
    TORCH_CHECK(ids_dtype == at::kInt || ids_dtype == at::kLong, "expected int32/int64 ids");

    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto ids = at::empty({rows, top_k}, logits.options().dtype(ids_dtype));
    auto weights = at::empty({rows, top_k}, bias.options());
    const bool* image = image_mask ? image_mask->data_ptr<bool>() : nullptr;
    const float* vision = vision_bias ? vision_bias->data_ptr<float>() : nullptr;
    auto launch_sel = [&](auto* out) {
        if (logits.scalar_type() == at::kBFloat16) {
            dsv41_router::select_routes_warp<dsv41_router::BF><<<rows, 32, 0, stream>>>(
                reinterpret_cast<const dsv41_router::BF*>(logits.data_ptr()),
                bias.data_ptr<float>(), image, vision, out, weights.data_ptr<float>(),
                experts, top_k, route_scale, ep_start, ep_size, foreign_id, mask_ep);
        } else {
            dsv41_router::select_routes_warp<float><<<rows, 32, 0, stream>>>(
                logits.data_ptr<float>(), bias.data_ptr<float>(), image, vision, out,
                weights.data_ptr<float>(), experts, top_k, route_scale,
                ep_start, ep_size, foreign_id, mask_ep);
        }
    };
    if (ids_dtype == at::kInt) launch_sel(ids.data_ptr<int32_t>());
    else launch_sel(ids.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, weights};
}
