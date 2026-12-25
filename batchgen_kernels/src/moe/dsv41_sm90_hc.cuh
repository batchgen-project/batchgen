#pragma once

// DeepSeek V4.1 four-stream HC. The Marlin extension owns the bindings.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <type_traits>

namespace dsv41_hc {
using bf16 = __nv_bfloat16;
constexpr int D = 5120;
constexpr int splits = D / 32;

__device__ __forceinline__ float divide(float a, float b) {
    float result;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ void store_sum(float* dst, float value) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    if ((threadIdx.x & 31) == 0) *dst = value;
}

struct PostTile {
    const bf16* x;
    const float* post;
    const float* comb;
    const float* pre;
    bf16* h_out;
    bf16* y_tmp;
};

// Stage one token per warp, then reuse each projection weight across the tile.
template<bool Fused, int Tile>
__global__ void project(const bf16* residual, int64_t stride_token, int64_t stride_copy,
                        const float* fn, float* partials, int m, PostTile tile) {
    constexpr int fields = Fused ? 26 : 25;
    const int split = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col = 32 * split + lane;
    const int first = blockIdx.y * Tile;
    __shared__ float sh_h[Tile][4][32];
    if (warp < Tile && first + warp < m) {
        const int t = first + warp;
        float* dst = partials + (t * splits + split) * fields;
        float r[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            r[j] = __bfloat162float(residual[t * stride_token + j * stride_copy + col]);
        float sq = 0, y = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float h;
            if constexpr (Fused) {
                // _post_tile stores comb[input, output] and disables FP fusion.
                float mixed = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    mixed = __fadd_rn(mixed, __fmul_rn(tile.comb[16*t + 4*i + j], r[i]));
                float x = __bfloat162float(tile.x[t * D + col]);
                bf16 out = __float2bfloat16_rn(__fadd_rn(mixed, __fmul_rn(tile.post[4*t+j], x)));
                tile.h_out[(4*t + j) * D + col] = out;
                h = __bfloat162float(out);
                y = __fadd_rn(y, __fmul_rn(tile.pre[4*t+j], h));
            } else {
                h = r[j];
            }
            sh_h[warp][j][lane] = h;
            sq += h * h;
        }
        store_sum(dst, sq);
        if constexpr (Fused) {
            bf16 rounded = __float2bfloat16_rn(y);
            tile.y_tmp[t * D + col] = rounded;
            y = __bfloat162float(rounded);
            store_sum(dst + 25, y * y);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int row = 3 * warp + r;
        float acc[Tile] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float w = fn[(4 * row + j) * D + col];
            #pragma unroll
            for (int b = 0; b < Tile; ++b)
                if (first + b < m)
                    acc[b] = __fadd_rn(acc[b], __fmul_rn(sh_h[b][j][lane], w));
        }
        #pragma unroll
        for (int b = 0; b < Tile; ++b) {
            if (first + b < m)
                store_sum(partials + ((first + b) * splits + split) * fields + 1 + row, acc[b]);
        }
    }
}

template<int Step>
__device__ __forceinline__ float sum4(float x) {
    x += __shfl_xor_sync(0xffffu, x, Step);
    return x + __shfl_xor_sync(0xffffu, x, 2 * Step);
}

template<bool HasInvRms>
__global__ void dsv41_sm90_hc_sinkhorn(
    const float* partials, const float* scale, const float* base,
    float* pre, float* post, float* comb, float* inv_rms, float eps) {
    constexpr int fields = HasInvRms ? 26 : 25;
    constexpr float hc_eps = 1.e-6f;
    const int t = blockIdx.x;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    // Split fields between warp groups. Splitting each stride-4 chain
    // into two stride-8 sums would change FP32 rounding.
    constexpr int half = (fields + 1) / 2;
    const int field = (warp / 4) * half + lane;
    __shared__ float sums[8][32];
    if (lane < half && field < fields) {
        float acc = 0;
        #pragma unroll 4
        for (int s = warp % 4; s < splits; s += 4)
            acc += partials[(t * splits + s) * fields + field];
        sums[warp][field] = acc;
    }
    __syncthreads();
    if (warp != 0) return;
    if (lane < fields) {
        const int w = lane < half ? 0 : 4;
        sums[0][lane] = (sums[w][lane] + sums[w+1][lane]) +
                        (sums[w+2][lane] + sums[w+3][lane]);
    }
    __syncwarp();
    if constexpr (HasInvRms) {
        if (lane == 0) inv_rms[t] = rsqrtf(divide(sums[0][25], D) + eps);
    }
    float inv = rsqrtf(divide(sums[0][0], 4 * D) + 1.e-20f);
    if (lane < 4) {
        float a = __fmul_rn(sums[0][1 + lane] * inv, scale[0]) + base[lane];
        float b = __fmul_rn(sums[0][5 + lane] * inv, scale[1]) + base[4 + lane];
        pre[4*t + lane] = divide(1.f, 1.f + expf(-a)) + hc_eps;
        post[4*t + lane] = divide(2.f, 1.f + expf(-b));
    }
    if (lane < 16) {
        float raw = __fmul_rn(sums[0][9 + lane] * inv, scale[2]) + base[8 + lane];
        float mx = fmaxf(raw, __shfl_xor_sync(0xffffu, raw, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffu, mx, 2));
        float v = expf(raw - mx);
        // Only the first row normalization adds epsilon after division.
        v = divide(v, sum4<1>(v)) + hc_eps;
        v = divide(v, sum4<4>(v) + hc_eps);
        #pragma unroll 1
        for (int i = 1; i < 20; ++i) {
            v = divide(v, sum4<1>(v) + hc_eps);
            v = divide(v, sum4<4>(v) + hc_eps);
        }
        comb[16*t + lane] = v;
    }
}

__global__ void dsv41_sm90_hc_rms_apply(
    const bf16* y, const float* inv, const float* weight, bf16* out) {
    const int t = blockIdx.y;
    const int pack = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = t * (D / 8) + pack;
    uint4 bits = reinterpret_cast<const uint4*>(y)[offset];
    bf16 values[8];
    memcpy(values, &bits, sizeof(bits));
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float* src = weight + 8 * pack + 4 * i;
        // A contiguous weight view can have a nonzero storage offset.
        float4 w = (reinterpret_cast<uintptr_t>(src) & 15)
            ? make_float4(src[0], src[1], src[2], src[3])
            : *reinterpret_cast<const float4*>(src);
        float scales[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = __bfloat162float(values[4*i+j]);
            values[4*i+j] = __float2bfloat16_rn(v * inv[t] * scales[j]);
        }
    }
    memcpy(&bits, values, sizeof(bits));
    reinterpret_cast<uint4*>(out)[offset] = bits;
}

template<bool HasRms>
__global__ void dsv41_sm90_hc_sinkhorn_rms_kernel(
    const float* __restrict__ partials, int n_splits, bool field_major,
    const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb,
    const bf16* __restrict__ y_tmp, const float* __restrict__ weight,
    bf16* __restrict__ x_out, float eps) {
    constexpr int fields = HasRms ? 26 : 25;
    constexpr float hc_eps = 1.e-6f;
    const int t = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float sums[fields];
    __shared__ float sh_inv;
    const float* row = partials + int64_t(t) * n_splits * fields;
    if (field_major) {
        #pragma unroll
        for (int field = warp; field < fields; field += 8) {
            const float* src = row + int64_t(field) * n_splits;
            float acc = 0.f;
            #pragma unroll 5
            for (int s = lane; s < n_splits; s += 32) acc += src[s];
            #pragma unroll
            for (int d = 16; d; d >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, d);
            if (!lane) sums[field] = acc;
            if constexpr (HasRms) {
                if (field == 25 && !lane) sh_inv = rsqrtf(acc * (1.f / float(D)) + eps);
            }
        }
    } else if (warp == 0 && lane < fields) {
        // Legacy split-major inputs retain their four interleaved FP32 sums.
        float a[4] = {};
        for (int s = 0; s < n_splits; s += 4) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (s + i < n_splits) a[i] += row[int64_t(s + i) * fields + lane];
        }
        float acc = (a[0] + a[1]) + (a[2] + a[3]);
        sums[lane] = acc;
        if constexpr (HasRms) {
            if (lane == 25) sh_inv = rsqrtf(acc * (1.f / float(D)) + eps);
        }
    }
    __syncthreads();
    if (warp == 0) {
        float inv = rsqrtf(sums[0] * (1.f / float(4 * D)) + 1.e-20f);
        if (lane < 4) {
            float a = __fmul_rn(sums[1 + lane] * inv, scale[0]) + base[lane];
            float b = __fmul_rn(sums[5 + lane] * inv, scale[1]) + base[4 + lane];
            pre[4 * t + lane] = __fdividef(1.f, 1.f + expf(-a)) + hc_eps;
            post[4 * t + lane] = __fdividef(2.f, 1.f + expf(-b));
        }
        if (lane < 16) {
            float raw = __fmul_rn(sums[9 + lane] * inv, scale[2]) + base[8 + lane];
            float mx = fmaxf(raw, __shfl_xor_sync(0xffffu, raw, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffu, mx, 2));
            float v = expf(raw - mx);
            v = __fdividef(v, sum4<1>(v)) + hc_eps;
            v = __fdividef(v, sum4<4>(v) + hc_eps);
            #pragma unroll
            for (int i = 1; i < 20; ++i) {
                v = __fdividef(v, sum4<1>(v) + hc_eps);
                v = __fdividef(v, sum4<4>(v) + hc_eps);
            }
            comb[16 * t + lane] = v;
        }
    } else if constexpr (HasRms) {
        // Warps 1..7 (224 threads) apply RMSNorm in parallel with warp 0 Sinkhorn.
        const float inv_rms = sh_inv;
        const int64_t row_pack_base = int64_t(t) * (D / 8);
        const uint4* y_vec = reinterpret_cast<const uint4*>(y_tmp) + row_pack_base;
        uint4* o_vec = reinterpret_cast<uint4*>(x_out) + row_pack_base;
        for (int pack = threadIdx.x - 32; pack < D / 8; pack += 224) {
            uint4 bits = __ldg(y_vec + pack);
            bf16 values[8];
            memcpy(values, &bits, sizeof(bits));
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float* src = weight + 8 * pack + 4 * i;
                float4 w = (reinterpret_cast<uintptr_t>(src) & 15)
                    ? make_float4(src[0], src[1], src[2], src[3])
                    : __ldg(reinterpret_cast<const float4*>(src));
                float scales[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = __bfloat162float(values[4 * i + j]);
                    values[4 * i + j] = __float2bfloat16_rn(v * inv_rms * scales[j]);
                }
            }
            memcpy(&bits, values, sizeof(bits));
            o_vec[pack] = bits;
        }
    }
}

using at::Tensor;

inline void check(const Tensor& tensor, at::Device device, at::IntArrayRef shape,
                  const char* name, at::ScalarType dtype = at::kFloat) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                tensor.is_contiguous() && tensor.sizes() == shape,
                "expected contiguous ", name, " of shape ", shape, " and dtype ", dtype,
                " on ", device);
}

inline int validate(const Tensor& residual, const Tensor& fn, const Tensor& scale,
                    const Tensor& base) {
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 &&
                residual.dim() == 3 && residual.size(0) >= 1 && residual.size(0) <= 128 &&
                residual.size(1) == 4 && residual.size(2) == D && residual.stride(2) == 1,
                "expected CUDA BF16 [1..128, 4, 5120] with unit inner stride");
    check(fn, residual.device(), {24, 4 * D}, "fn");
    check(scale, residual.device(), {3}, "scale");
    check(base, residual.device(), {24}, "base");
    return static_cast<int>(residual.size(0));
}

inline bf16* data_bf16(const Tensor& tensor) {
    return reinterpret_cast<bf16*>(tensor.data_ptr<at::BFloat16>());
}

template<bool Fused>
inline auto mixes(const Tensor& residual, const Tensor& fn, const Tensor& scale,
                  const Tensor& base, int m, cudaStream_t stream, PostTile tile,
                  float* inv, float eps) {
    Tensor partials = at::empty({m, splits, Fused ? 26 : 25}, fn.options());
    auto pre = at::empty({m, 4}, fn.options());
    auto post = at::empty_like(pre);
    auto comb = at::empty({m, 4, 4}, fn.options());
    auto launch = [&](auto size) {
        constexpr int tile_m = decltype(size)::value;
        dim3 grid(splits, (m + tile_m - 1) / tile_m);
        project<Fused, tile_m><<<grid, 256, 0, stream>>>(
            data_bf16(residual), residual.stride(0), residual.stride(1),
            fn.data_ptr<float>(), partials.data_ptr<float>(), m, tile);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (m == 1) launch(std::integral_constant<int, 1>{});
    else if (m == 2) launch(std::integral_constant<int, 2>{});
    else if (m <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    dsv41_sm90_hc_sinkhorn<Fused><<<m, 256, 0, stream>>>(
        partials.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
        pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(), inv, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(pre, post, comb);
}
}  // namespace dsv41_hc

inline auto dsv41_sm90_hc_mixes(const at::Tensor& residual, const at::Tensor& fn,
                                const at::Tensor& scale, const at::Tensor& base) {
    const int m = dsv41_hc::validate(residual, fn, scale, base);
    c10::cuda::CUDAGuard guard(residual.device());
    return dsv41_hc::mixes<false>(residual, fn, scale, base, m,
                                  at::cuda::getCurrentCUDAStream(), {}, nullptr, 0.f);
}

inline auto dsv41_sm90_hc_post_pre_rms_mixes(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post,
    const at::Tensor& comb, const at::Tensor& next_pre, const at::Tensor& next_weight,
    double eps, const at::Tensor& next_fn, const at::Tensor& next_scale,
    const at::Tensor& next_base) {
    using namespace dsv41_hc;
    const int m = validate(residual, next_fn, next_scale, next_base);
    const auto device = residual.device();
    check(x, device, {m, D}, "x", at::kBFloat16);
    check(post, device, {m, 4}, "post");
    check(comb, device, {m, 4, 4}, "comb");
    check(next_pre, device, {m, 4}, "next_pre");
    check(next_weight, device, {D}, "next_weight");
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h = at::empty({m, 4, D}, x.options());
    auto y = at::empty({m, D}, x.options());
    auto out = at::empty_like(y);
    auto inv = at::empty({m}, next_fn.options());
    PostTile tile{data_bf16(x), post.data_ptr<float>(), comb.data_ptr<float>(),
                  next_pre.data_ptr<float>(), data_bf16(h), data_bf16(y)};
    auto result = mixes<true>(residual, next_fn, next_scale, next_base, m, stream, tile,
                              inv.data_ptr<float>(), static_cast<float>(eps));
    dim3 grid(D / (8 * 128), m);
    dsv41_sm90_hc_rms_apply<<<grid, 128, 0, stream>>>(
        data_bf16(y), inv.data_ptr<float>(), next_weight.data_ptr<float>(), data_bf16(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::tuple_cat(std::make_tuple(h, out), result);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> dsv41_sm90_hc_sinkhorn_rms(
    const at::Tensor& partials, const at::Tensor& scale, const at::Tensor& base,
    const std::optional<at::Tensor>& y_tmp, const std::optional<at::Tensor>& weight,
    double eps) {
    using namespace dsv41_hc;
    const bool has_rms = y_tmp.has_value();
    const int fields = has_rms ? 26 : 25;
    TORCH_CHECK(has_rms == weight.has_value(), "y_tmp and weight must be provided together");
    TORCH_CHECK(partials.is_cuda() && partials.is_contiguous() &&
                partials.scalar_type() == at::kFloat && partials.dim() == 3 &&
                partials.size(0) >= 1 && partials.size(0) <= 128 &&
                partials.size(1) >= 1 && partials.size(2) >= 1 &&
                (partials.size(1) == fields || partials.size(2) == fields),
                "expected contiguous CUDA FP32 partials[m, fields, splits] or [m, splits, fields]");
    const int m = static_cast<int>(partials.size(0));
    // A square trailing shape is indistinguishable from the original ABI.
    const bool field_major = partials.size(2) != fields;
    const int n_splits = static_cast<int>(partials.size(field_major ? 2 : 1));
    const auto device = partials.device();
    check(scale, device, {3}, "scale");
    check(base, device, {24}, "base");
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto pre = at::empty({m, 4}, partials.options());
    auto post = at::empty_like(pre);
    auto comb = at::empty({m, 4, 4}, partials.options());
    at::Tensor x_out;
    if (has_rms) {
        check(*y_tmp, device, {m, D}, "y_tmp", at::kBFloat16);
        check(*weight, device, {D}, "weight");
        x_out = at::empty_like(*y_tmp);
        dsv41_sm90_hc_sinkhorn_rms_kernel<true><<<m, 256, 0, stream>>>(
            partials.data_ptr<float>(), n_splits, field_major, scale.data_ptr<float>(), base.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            data_bf16(*y_tmp), weight->data_ptr<float>(), data_bf16(x_out),
            static_cast<float>(eps));
    } else {
        x_out = at::empty({0}, partials.options().dtype(at::kBFloat16));
        dsv41_sm90_hc_sinkhorn_rms_kernel<false><<<m, 256, 0, stream>>>(
            partials.data_ptr<float>(), n_splits, field_major, scale.data_ptr<float>(), base.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            nullptr, nullptr, nullptr, 0.f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pre, post, comb, x_out};
}
