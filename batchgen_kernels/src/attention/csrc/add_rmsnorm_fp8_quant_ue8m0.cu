// Blackwell version of add_rmsnorm_fp8_quant.cu. The normalization math and
// reduction tree are unchanged. Only FP8 scales/payloads use UE8M0, and all
// padding scales are 1.0. Keep the original Hopper translation unit intact.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <vector>


namespace {

constexpr int kHiddenSize = 6144;
constexpr int kVectorWidth = 8;
constexpr int kVectorThreads = kHiddenSize / kVectorWidth;   // 768
constexpr int kVectorWarps = kVectorThreads / 32;            // 24
constexpr int kQuantBlock = 128;                             // fp8 scale block
constexpr int kNumQuantBlocks = kHiddenSize / kQuantBlock;   // 48
constexpr int kThreadsPerQuantBlock = kQuantBlock / kVectorWidth;  // 16

constexpr float kFp8SafeMax = 448.0f;
constexpr float kFp8SafeMaxInv = static_cast<float>(1.0 / 448.0);
constexpr float kFp8MinNormal = 1.52587890625e-05f;
constexpr float kPaddingScale = 1.0f;
constexpr float kFiniteBound = 1e30f;

struct alignas(16) BFloat16x8 {
    __nv_bfloat16 values[kVectorWidth];
};

static_assert(sizeof(BFloat16x8) == 16, "BFloat16x8 must be 16 bytes");
static_assert(sizeof(at::BFloat16) == sizeof(__nv_bfloat16),
              "at::BFloat16 and __nv_bfloat16 must have the same size");

struct alignas(8) Fp8x8 {
    __nv_fp8_storage_t values[kVectorWidth];
};

static_assert(sizeof(Fp8x8) == 8, "Fp8x8 must be 8 bytes");
static_assert(sizeof(at::Float8_e4m3fn) == sizeof(__nv_fp8_storage_t),
              "at::Float8_e4m3fn and __nv_fp8_storage_t must have the same size");

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_24(
    float val,
    float* warp_sums)
{
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < kVectorWarps) ? warp_sums[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ __forceinline__ float div_full_f32(float a, float b) {
    float result;
    asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float quant_block_amax(float val) {
    #pragma unroll
    for (int offset = 1; offset < kThreadsPerQuantBlock; offset <<= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__global__ void add_rmsnorm_bf16_6144_fp8_quant_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ normed_out,
    __nv_fp8_storage_t* __restrict__ quant_out,
    float* __restrict__ quant_scale,
    int64_t scale_stride_m,
    int64_t scale_stride_b,
    float eps,
    const int* __restrict__ norm_num_valid_ptr,
    const int* __restrict__ quant_num_valid_ptr,
    const __nv_bfloat16* __restrict__ row_valid_ptr)
{
    const int row = blockIdx.x;

    const bool quant_skip =
        (quant_num_valid_ptr != nullptr) && (row >= *quant_num_valid_ptr);
    const bool norm_skip =
        (norm_num_valid_ptr != nullptr) && (row >= *norm_num_valid_ptr);

    const int64_t vector_index =
        static_cast<int64_t>(row) * kVectorThreads + threadIdx.x;

    if (quant_skip) {
        Fp8x8 zeros;
        #pragma unroll
        for (int i = 0; i < kVectorWidth; ++i) {
            zeros.values[i] = __nv_cvt_float_to_fp8(
                0.0f, __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<Fp8x8*>(quant_out)[vector_index] = zeros;
        if (threadIdx.x < kNumQuantBlocks) {
            quant_scale[static_cast<int64_t>(row) * scale_stride_m
                        + static_cast<int64_t>(threadIdx.x) * scale_stride_b] =
                kPaddingScale;
        }
    }

    if (norm_skip) {
        return;
    }

    const bool row_valid =
        (row_valid_ptr == nullptr) || (__bfloat162float(row_valid_ptr[row]) != 0.0f);

    __shared__ float warp_sums[kVectorWarps];
    __shared__ float s_inv_rms;

    auto* residual_vectors = reinterpret_cast<BFloat16x8*>(residual);
    const auto* hidden_vectors = reinterpret_cast<const BFloat16x8*>(hidden);
    const auto* weight_vectors = reinterpret_cast<const BFloat16x8*>(weight);
    auto* output_vectors = reinterpret_cast<BFloat16x8*>(normed_out);

    BFloat16x8 residual_vector = residual_vectors[vector_index];
    BFloat16x8 hidden_vector = hidden_vectors[vector_index];
    BFloat16x8 rounded_sum;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        float h = row_valid ? __bfloat162float(hidden_vector.values[i]) : 0.0f;
        float sum = __bfloat162float(residual_vector.values[i]) + h;
        rounded_sum.values[i] = __float2bfloat16_rn(sum);
        sum_sq = fmaf(sum, sum, sum_sq);
    }
    residual_vectors[vector_index] = rounded_sum;

    float total = block_reduce_sum_24(sum_sq, warp_sums);
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf(total / kHiddenSize + eps);
    }
    __syncthreads();

    BFloat16x8 weight_vector = weight_vectors[threadIdx.x];
    BFloat16x8 output_vector;
    #pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        float val = __bfloat162float(rounded_sum.values[i]);
        float scale = __bfloat162float(weight_vector.values[i]);
        output_vector.values[i] = __float2bfloat16_rn(val * s_inv_rms * scale);
    }
    output_vectors[vector_index] = output_vector;

    if (quant_skip) {
        return;
    }

    float normed[kVectorWidth];
    #pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        normed[i] = __bfloat162float(output_vector.values[i]);
        if (!isfinite(normed[i])) { asm volatile("trap;"); }
    }
    float amax = fabsf(normed[0]);
    #pragma unroll
    for (int i = 1; i < kVectorWidth; ++i) {
        amax = fmaxf(amax, fabsf(normed[i]));
    }
    amax = quant_block_amax(amax);
    amax = fmaxf(amax, kFp8MinNormal);
    const float raw_scale = fmaxf(__fdiv_rn(amax, kFp8SafeMax), 0x1p-24f);
    const float scale = __uint_as_float(
        (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u);

    Fp8x8 quantized;
    #pragma unroll
    for (int i = 0; i < kVectorWidth; ++i) {
        float q = div_full_f32(normed[i], scale);
        q = fminf(q, kFp8SafeMax);
        q = fmaxf(q, -kFp8SafeMax);
        const bool is_finite = fabsf(q) < kFiniteBound;
        q = is_finite ? q : 0.0f;
        quantized.values[i] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    }
    reinterpret_cast<Fp8x8*>(quant_out)[vector_index] = quantized;

    if (threadIdx.x % kThreadsPerQuantBlock == 0) {
        const int block_id = threadIdx.x / kThreadsPerQuantBlock;
        quant_scale[static_cast<int64_t>(row) * scale_stride_m
                    + static_cast<int64_t>(block_id) * scale_stride_b] = scale;
    }
}

inline bool is_aligned_16(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
}

void check_num_valid(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kInt32,
                name, " must be int32, got ", t.scalar_type());
    TORCH_CHECK(t.numel() == 1,
                name, " must contain one element, got ", t.numel());
}

}  // namespace

std::vector<torch::Tensor> add_rmsnorm_fp8_quant_forward(
    torch::Tensor residual,
    torch::Tensor hidden,
    torch::Tensor weight,
    double eps,
    c10::optional<torch::Tensor> norm_num_valid_tokens,
    c10::optional<torch::Tensor> quant_num_valid_tokens,
    c10::optional<torch::Tensor> row_valid_mask,
    bool scale_tma_aligned)
{
    TORCH_CHECK(residual.is_cuda(), "residual must be CUDA");
    TORCH_CHECK(at::cuda::getDeviceProperties(residual.get_device())->major == 10,
                "UE8M0 add+RMSNorm requires Blackwell");
    TORCH_CHECK(hidden.is_cuda(), "hidden must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(residual.scalar_type() == at::ScalarType::BFloat16,
                "fused add+RMSNorm+FP8 requires bf16 residual, got ",
                residual.scalar_type());
    TORCH_CHECK(hidden.scalar_type() == at::ScalarType::BFloat16,
                "fused add+RMSNorm+FP8 requires bf16 hidden, got ",
                hidden.scalar_type());
    TORCH_CHECK(weight.scalar_type() == at::ScalarType::BFloat16,
                "fused add+RMSNorm+FP8 requires bf16 weight, got ",
                weight.scalar_type());

    residual = residual.contiguous();
    hidden = hidden.contiguous();
    weight = weight.contiguous();

    auto sizes = residual.sizes();
    const int hidden_size = sizes[sizes.size() - 1];
    TORCH_CHECK(hidden_size == kHiddenSize,
                "fused add+RMSNorm+FP8 is the hidden-size-", kHiddenSize,
                " version; got hidden_size=", hidden_size,
                ". Select GLM5_NORM_QUANT_FUSE=False for other widths.");
    TORCH_CHECK(residual.numel() == hidden.numel(),
                "residual and hidden must have the same number of elements (",
                residual.numel(), " vs ", hidden.numel(), ")");
    TORCH_CHECK(weight.numel() == kHiddenSize,
                "weight must hold ", kHiddenSize, " elements, got ",
                weight.numel());

    const int64_t num_rows = residual.numel() / hidden_size;

    auto normed_out = torch::empty_like(residual);
    auto quant_out = torch::empty(
        {num_rows, static_cast<int64_t>(kHiddenSize)},
        residual.options().dtype(torch::kFloat8_e4m3fn));

    torch::Tensor quant_scale;
    if (scale_tma_aligned) {
        const int64_t aligned_m = ((num_rows + 3) / 4) * 4;
        quant_scale = torch::ones(
            {static_cast<int64_t>(kNumQuantBlocks), aligned_m},
            residual.options().dtype(torch::kFloat32))
            .transpose(0, 1)
            .slice(0, 0, num_rows);
    } else {
        quant_scale = torch::ones(
            {num_rows, static_cast<int64_t>(kNumQuantBlocks)},
            residual.options().dtype(torch::kFloat32));
    }

    if (num_rows == 0) {
        return {normed_out, residual, quant_out, quant_scale};
    }

    const int* norm_num_valid_ptr = nullptr;
    if (norm_num_valid_tokens.has_value() && norm_num_valid_tokens->defined()) {
        check_num_valid(*norm_num_valid_tokens, "norm_num_valid_tokens");
        norm_num_valid_ptr = norm_num_valid_tokens->data_ptr<int>();
    }
    const int* quant_num_valid_ptr = nullptr;
    if (quant_num_valid_tokens.has_value() && quant_num_valid_tokens->defined()) {
        check_num_valid(*quant_num_valid_tokens, "quant_num_valid_tokens");
        quant_num_valid_ptr = quant_num_valid_tokens->data_ptr<int>();
    }
    TORCH_CHECK(norm_num_valid_ptr == nullptr
                || norm_num_valid_ptr == quant_num_valid_ptr,
                "norm_num_valid_tokens requires quant_num_valid_tokens to be "
                "the SAME tensor: a row the norm skips has undefined "
                "normed_out bytes, so its FP8 output cannot be reproduced");

    const bool has_row_mask = row_valid_mask.has_value() && row_valid_mask->defined();
    torch::Tensor row_mask;
    if (has_row_mask) {
        row_mask = *row_valid_mask;
        TORCH_CHECK(row_mask.is_cuda(), "row_valid_mask must be CUDA");
        TORCH_CHECK(row_mask.scalar_type() == residual.scalar_type(),
                    "row_valid_mask dtype must match residual dtype");
        TORCH_CHECK(row_mask.numel() == num_rows,
                    "row_valid_mask must have one entry per row (expected ",
                    num_rows, ", got ", row_mask.numel(), ")");
        row_mask = row_mask.contiguous();
    }

    TORCH_CHECK(is_aligned_16(residual.data_ptr<at::BFloat16>())
                && is_aligned_16(hidden.data_ptr<at::BFloat16>())
                && is_aligned_16(weight.data_ptr<at::BFloat16>())
                && is_aligned_16(normed_out.data_ptr<at::BFloat16>()),
                "fused add+RMSNorm+FP8 requires 16-byte aligned bf16 operands");

    const int64_t scale_stride_m = quant_scale.stride(0);
    const int64_t scale_stride_b = quant_scale.stride(1);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    add_rmsnorm_bf16_6144_fp8_quant_kernel<<<
        static_cast<int>(num_rows), kVectorThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_fp8_storage_t*>(
            quant_out.data_ptr<at::Float8_e4m3fn>()),
        quant_scale.data_ptr<float>(),
        scale_stride_m,
        scale_stride_b,
        static_cast<float>(eps),
        norm_num_valid_ptr,
        quant_num_valid_ptr,
        has_row_mask
            ? reinterpret_cast<const __nv_bfloat16*>(
                  row_mask.data_ptr<at::BFloat16>())
            : nullptr);

    return {normed_out, residual, quant_out, quant_scale};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_rmsnorm_fp8_quant_forward", &add_rmsnorm_fp8_quant_forward,
          "Fused Add + RMSNorm + per-token 128-block FP8 e4m3 cast (CUDA, "
          "hidden_size 6144)",
          py::arg("residual"),
          py::arg("hidden"),
          py::arg("weight"),
          py::arg("eps"),
          py::arg("norm_num_valid_tokens") = c10::nullopt,
          py::arg("quant_num_valid_tokens") = c10::nullopt,
          py::arg("row_valid_mask") = c10::nullopt,
          py::arg("scale_tma_aligned") = false);
}
