// AOT NVLS (NVLink Sharp multicast) BF16 prefill reduce-scatter kernel.
// Performs FP32-accumulated BF16 reduce-scatter via multimem.ld_reduce across
// symmetric NVSwitch multicast slots with CTA-capped grid so concurrent MoE
// GEMMs retain the majority of SMs.
#include <torch/python.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace prefill_nvls_rs {
namespace {

constexpr int kSlots = 2;
constexpr int kMaxCtas = 256;
constexpr int kBlockThreads = 512;
constexpr int kDefaultMaxCtas = 24;

struct alignas(128) McSem {
    int32_t rel;
};

struct PrefillRsSemaphores {
    McSem ready[kSlots][kMaxCtas];
    McSem done[kSlots][kMaxCtas];
};

__host__ __device__ __forceinline__ size_t align128(size_t n) {
    return (n + 127) & ~size_t(127);
}

__device__ __forceinline__ uint64_t timer_ns() {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ uint4 multicast_sum_bf16x8(const uint4* src) {
    uint4 v{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(src)
        : "memory");
#else
    (void)src;
    __trap();
#endif
    return v;
}

__device__ __forceinline__ void mc_barrier_rel_acq(
    uint8_t* local_base,
    uint8_t* mc_base,
    McSem& sem,
    int world_size,
    uint64_t timeout_ns
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        auto* local = &sem.rel;
        auto* mc = mc_base + (reinterpret_cast<uint8_t*>(local) - local_base);
        // Publish one credit across all ranks with release.sys ordering, then
        // debit world_size locally with acquire.sys ordering.
        asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                     :: "l"(mc) : "memory");
        int old;
        const int debit = -world_size;
        asm volatile("atom.acquire.sys.global.add.s32 %0, [%1], %2;"
                     : "=r"(old) : "l"(local), "r"(debit) : "memory");
        if (old < world_size) {
            const uint64_t start = timer_ns();
            int balance;
            do {
                #pragma unroll 1
                for (int attempt = 0; attempt < 256; ++attempt) {
                    asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                                 : "=r"(balance) : "l"(local) : "memory");
                    if (balance >= 0) break;
                }
                if (balance >= 0) break;
                if (timer_ns() - start >= timeout_ns) __trap();
            } while (true);
        }
    }
    __syncthreads();
#else
    (void)local_base;
    (void)mc_base;
    (void)sem;
    (void)world_size;
    (void)timeout_ns;
    __trap();
#endif
}

__global__ __launch_bounds__(kBlockThreads) void prefill_nvls_rs_bf16_kernel(
    uint8_t* local_base,
    uint8_t* mc_base,
    size_t slot_offset,
    int slot_idx,
    int rank,
    int world_size,
    int64_t rows_per_rank,
    int64_t hidden_vecs,
    uint4* __restrict__ out_u4,
    uint64_t timeout_ns
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto* sems = reinterpret_cast<PrefillRsSemaphores*>(local_base);
    // Pre-barrier: ensure all ranks finished writing slot_idx before reading.
    mc_barrier_rel_acq(
        local_base, mc_base, sems->ready[slot_idx][blockIdx.x], world_size, timeout_ns);

    const int64_t shard_vecs = rows_per_rank * hidden_vecs;
    const uint4* mc_shard = reinterpret_cast<const uint4*>(mc_base + slot_offset)
                            + int64_t(rank) * shard_vecs;
    const int64_t vec_stride = int64_t(gridDim.x) * kBlockThreads;
    const int64_t unroll_stride = vec_stride * 4;
    int64_t idx = int64_t(blockIdx.x) * kBlockThreads + threadIdx.x;

    for (; idx + vec_stride * 3 < shard_vecs; idx += unroll_stride) {
        const uint4 v0 = multicast_sum_bf16x8(mc_shard + idx);
        const uint4 v1 = multicast_sum_bf16x8(mc_shard + idx + vec_stride);
        const uint4 v2 = multicast_sum_bf16x8(mc_shard + idx + vec_stride * 2);
        const uint4 v3 = multicast_sum_bf16x8(mc_shard + idx + vec_stride * 3);
        out_u4[idx] = v0;
        out_u4[idx + vec_stride] = v1;
        out_u4[idx + vec_stride * 2] = v2;
        out_u4[idx + vec_stride * 3] = v3;
    }
    for (; idx < shard_vecs; idx += vec_stride) {
        out_u4[idx] = multicast_sum_bf16x8(mc_shard + idx);
    }

    // Post-barrier: ensure all ranks finished reading slot_idx before any rank
    // can overwrite the slot on a subsequent stripe or layer.
    mc_barrier_rel_acq(
        local_base, mc_base, sems->done[slot_idx][blockIdx.x], world_size, timeout_ns);
#else
    (void)local_base;
    (void)mc_base;
    (void)slot_offset;
    (void)slot_idx;
    (void)rank;
    (void)world_size;
    (void)rows_per_rank;
    (void)hidden_vecs;
    (void)out_u4;
    (void)timeout_ns;
    __trap();
#endif
}

bool tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
    const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
    return a.nbytes() > 0 && b.nbytes() > 0 && ap < bp + b.nbytes() && bp < ap + a.nbytes();
}

class PrefillNvlsRsWorkspace {
    at::Tensor local_buf_;
    uint8_t* local_base_ = nullptr;
    uint8_t* mc_base_ = nullptr;
    int rank_ = 0;
    int world_size_ = 0;
    int64_t max_rows_ = 0;
    int64_t hidden_size_ = 0;
    int max_ctas_ = kDefaultMaxCtas;
    uint64_t timeout_ns_ = 0;
    size_t sem_bytes_ = 0;
    size_t slot_bytes_ = 0;
    at::Device device_;
    bool closed_ = false;

    size_t slot_offset(int slot_idx) const {
        return sem_bytes_ + size_t(slot_idx) * slot_bytes_;
    }

public:
    static size_t storage_bytes(int64_t max_rows, int64_t hidden_size) {
        TORCH_CHECK(max_rows > 0, "max_rows must be positive, got ", max_rows);
        TORCH_CHECK(hidden_size > 0 && hidden_size % 8 == 0,
                    "hidden_size must be a positive multiple of 8, got ", hidden_size);
        const size_t sem_bytes = align128(sizeof(PrefillRsSemaphores));
        const size_t slot_bytes = align128(
            size_t(max_rows) * size_t(hidden_size) * sizeof(__nv_bfloat16));
        return sem_bytes + size_t(kSlots) * slot_bytes;
    }

    PrefillNvlsRsWorkspace(
        at::Tensor local_buf,
        uintptr_t mc_ptr,
        int rank,
        int world_size,
        int64_t max_rows,
        int64_t hidden_size,
        int max_ctas,
        uint64_t timeout_ns
    ) : local_buf_(std::move(local_buf)),
        rank_(rank),
        world_size_(world_size),
        max_rows_(max_rows),
        hidden_size_(hidden_size),
        max_ctas_(max_ctas),
        timeout_ns_(timeout_ns),
        device_(at::kCUDA, c10::cuda::current_device()) {
        TORCH_CHECK(world_size >= 2, "NVLS reduce-scatter requires world_size >= 2");
        TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank, " for world_size ", world_size);
        TORCH_CHECK(max_ctas >= 1 && max_ctas <= kMaxCtas,
                    "max_ctas must be in [1, ", kMaxCtas, "], got ", max_ctas);
        TORCH_CHECK(timeout_ns > 0, "timeout_ns must be positive");
        TORCH_CHECK(mc_ptr != 0 && mc_ptr % 128 == 0,
                    "NVLS multicast pointer must be nonzero and 128-byte aligned");

        const size_t expected_bytes = storage_bytes(max_rows, hidden_size);
        TORCH_CHECK(local_buf_.is_cuda() && local_buf_.device() == device_ &&
                    local_buf_.scalar_type() == at::kByte && local_buf_.is_contiguous() &&
                    local_buf_.dim() == 1 &&
                    static_cast<size_t>(local_buf_.numel()) >= expected_bytes,
                    "local_buf must be contiguous CUDA uint8 with at least ", expected_bytes, " bytes");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(local_buf_.data_ptr()) % 128 == 0,
                    "local_buf must be 128-byte aligned");

        c10::cuda::CUDAGuard guard(device_);
        int major = 0, sms = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_.index()));
        TORCH_CHECK(major >= 9, "NVLS multimem reduce-scatter requires compute capability >= 9");
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_.index()));
        TORCH_CHECK(sms > 0, "invalid SM count");

        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, prefill_nvls_rs_bf16_kernel));
        TORCH_CHECK(attrs.localSizeBytes == 0,
                    "prefill_nvls_rs_bf16_kernel requires zero local-memory usage");
        int blocks_per_sm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, prefill_nvls_rs_bf16_kernel, kBlockThreads, 0));
        TORCH_CHECK(max_ctas_ <= sms * blocks_per_sm,
                    "max_ctas (", max_ctas_, ") exceeds resident capacity (",
                    sms * blocks_per_sm, ")");

        sem_bytes_ = align128(sizeof(PrefillRsSemaphores));
        slot_bytes_ = align128(size_t(max_rows) * size_t(hidden_size) * sizeof(__nv_bfloat16));
        local_base_ = local_buf_.data_ptr<uint8_t>();
        mc_base_ = reinterpret_cast<uint8_t*>(mc_ptr);

        // Zero all semaphore counters before any rank can launch.
        local_buf_.narrow(0, 0, static_cast<int64_t>(sem_bytes_)).zero_();
    }

    at::Tensor slot_tensor(int slot_idx, int64_t rows) const {
        TORCH_CHECK(!closed_, "PrefillNvlsRsWorkspace is closed");
        TORCH_CHECK(slot_idx == 0 || slot_idx == 1,
                    "slot_idx must be 0 or 1, got ", slot_idx);
        TORCH_CHECK(rows > 0 && rows <= max_rows_,
                    "rows must be in [1, ", max_rows_, "], got ", rows);
        const int64_t byte_offset = static_cast<int64_t>(slot_offset(slot_idx));
        const int64_t byte_len = rows * hidden_size_ * static_cast<int64_t>(sizeof(__nv_bfloat16));
        return local_buf_.narrow(0, byte_offset, byte_len)
            .view(at::kBFloat16)
            .view({rows, hidden_size_});
    }

    void reduce_scatter(int slot_idx, int64_t rows, const at::Tensor& out_shard) const {
        TORCH_CHECK(!closed_, "PrefillNvlsRsWorkspace is closed");
        TORCH_CHECK(slot_idx == 0 || slot_idx == 1,
                    "slot_idx must be 0 or 1, got ", slot_idx);
        TORCH_CHECK(rows > 0 && rows <= max_rows_,
                    "rows must be in [1, ", max_rows_, "], got ", rows);
        TORCH_CHECK(rows % world_size_ == 0,
                    "rows (", rows, ") must be divisible by world_size (", world_size_, ")");
        const int64_t rows_per_rank = rows / world_size_;
        TORCH_CHECK(out_shard.is_cuda() && out_shard.device() == device_ &&
                    out_shard.scalar_type() == at::kBFloat16 &&
                    out_shard.is_contiguous() &&
                    out_shard.sizes() == at::IntArrayRef({rows_per_rank, hidden_size_}),
                    "out_shard must be contiguous BF16 [", rows_per_rank, ", ",
                    hidden_size_, "] on ", device_);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(out_shard.data_ptr()) % 16 == 0,
                    "out_shard must be 16-byte aligned");
        TORCH_CHECK(!tensors_overlap(local_buf_, out_shard),
                    "out_shard must not overlap symmetric NVLS workspace");

        c10::cuda::CUDAGuard guard(device_);
        const int64_t hidden_vecs = hidden_size_ / 8;
        const int64_t shard_vecs = rows_per_rank * hidden_vecs;
        const int64_t needed_ctas = (shard_vecs + kBlockThreads - 1) / kBlockThreads;
        const int grid = static_cast<int>(
            std::max<int64_t>(1, std::min<int64_t>(max_ctas_, needed_ctas)));
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_.index());

        prefill_nvls_rs_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
            local_base_,
            mc_base_,
            slot_offset(slot_idx),
            slot_idx,
            rank_,
            world_size_,
            rows_per_rank,
            hidden_vecs,
            reinterpret_cast<uint4*>(out_shard.data_ptr()),
            timeout_ns_);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    void release() {
        if (closed_) return;
        closed_ = true;
        local_base_ = nullptr;
        mc_base_ = nullptr;
        local_buf_.reset();
    }
};

}  // namespace
}  // namespace prefill_nvls_rs

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using prefill_nvls_rs::PrefillNvlsRsWorkspace;
    pybind11::class_<PrefillNvlsRsWorkspace>(m, "PrefillNvlsRsWorkspace")
        .def(pybind11::init<at::Tensor, uintptr_t, int, int, int64_t, int64_t, int, uint64_t>(),
             pybind11::arg("local_buf"),
             pybind11::arg("mc_ptr"),
             pybind11::arg("rank"),
             pybind11::arg("world_size"),
             pybind11::arg("max_rows"),
             pybind11::arg("hidden_size"),
             pybind11::arg("max_ctas") = prefill_nvls_rs::kDefaultMaxCtas,
             pybind11::arg("timeout_ns") = uint64_t(600) * 1000000000ULL)
        .def_static("storage_bytes", &PrefillNvlsRsWorkspace::storage_bytes)
        .def("slot_tensor", &PrefillNvlsRsWorkspace::slot_tensor)
        .def("reduce_scatter", &PrefillNvlsRsWorkspace::reduce_scatter)
        .def("release", &PrefillNvlsRsWorkspace::release);
}
