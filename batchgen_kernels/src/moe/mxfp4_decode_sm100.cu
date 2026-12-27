// AOT binding for the persistent routed MXFP8 x MXFP4 decode kernel.
// The plan owns all mutable storage and both immutable weight tensor maps.
#include <torch/python.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "../utils/cuda_tensormap_compat.cuh"
#include "mxfp4_decode/nvlink.cuh"
#include "mxfp4_decode/nvlink_attn_res.cuh"

namespace mxfp4_decode {

namespace {

void check(const at::Tensor& t, const char* name, at::Device device,
           at::ScalarType dtype, at::IntArrayRef shape, size_t alignment = 1) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                    t.sizes() == shape && t.is_contiguous(),
                name, " requires contiguous ", dtype, " ", shape, " on ",
                device);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                name, " requires ", alignment, "-byte alignment");
}

class MoeNvlinkIpcWorkspace {
    std::vector<at::Tensor> buffers_;
    at::Tensor local_;
    PeerWorkspace ws_{};
    NvlsWorkspace nvls_{};
    GatherWorkspace ag_{};
    mutable cudaLaunchAttribute launch_attrs_[1]{};
    int pdl_attrs_ = 0;
    at::Tensor packed_rows_;
    at::Tensor nvls_control_;
    int capacity_;
    int grid_cap_ = kNvlsGrid;
    int fin_one_shot_max_ = kFinOneShot;
    int cluster_finalize_max_ = 0;
    int cluster4_finalize_max_ = 0;
    int cluster2_finalize_max_ = 0;
    int fin_2shot_grid_ = kNvlsGrid;
    at::Device device_;

    static void check_allocation_stream() {
        cudaStreamCaptureStatus capture;
        C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &capture));
        TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "prepare MoE IPC before CUDA graph capture");
    }

    void configure_pdl() {
        int major;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_.index()));
        pdl_attrs_ = major >= 9 ? 1 : 0;
        launch_attrs_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        launch_attrs_[0].val.programmaticStreamSerializationAllowed = 1;
    }

    cudaLaunchConfig_t config(int tokens, int nvls_grid = 0) const {
        cudaLaunchConfig_t cfg{};
        cfg.stream = c10::cuda::getCurrentCUDAStream(device_.index());
        cfg.gridDim = nvls_.mc ? nvls_grid : std::min(tokens, ws_.grid_cap);
        cfg.attrs = launch_attrs_;
        cfg.numAttrs = pdl_attrs_;
        cfg.blockDim = kPeerThreads;
        return cfg;
    }

    size_t nvls_finalize_smem(int tokens) const {
        const int vecs = ws_.hidden / 8;
        if (tokens <= fin_one_shot_max_)
            return FinOneShotConfig(tokens, vecs, grid_cap_).smem;
        return 2 * sizeof(uint4) * std::max(0, vecs / kPeers - kFin2ShotThreads);
    }

    template <bool kTriggerAfterPush>
    static auto nvls_one_shot_kernel_impl(int top_k, int threads) {
#define FIN_THREADS(T) case T: return top_k == 16 ? moe_finalize_ar_rmsnorm_nvls_1shot<16, T, kTriggerAfterPush> \
                                                 : moe_finalize_ar_rmsnorm_nvls_1shot<0, T, kTriggerAfterPush>
        switch (threads) {
            FIN_THREADS(32);
            FIN_THREADS(64);
            FIN_THREADS(128);
            FIN_THREADS(256);
            FIN_THREADS(512);
            default: TORCH_CHECK(false, "invalid finalize CTA size");
        }
#undef FIN_THREADS
    }

    static auto nvls_one_shot_kernel(int top_k, int threads, bool trigger_after_push) {
        return trigger_after_push ? nvls_one_shot_kernel_impl<true>(top_k, threads)
                                  : nvls_one_shot_kernel_impl<false>(top_k, threads);
    }

    bool cluster_finalize(int tokens, int hidden) const {
        const int vecs = hidden / 8;
        return cluster_finalize_max_ > 0 && tokens >= 1 &&
               tokens <= std::min({capacity_, kFinOneShot, cluster_finalize_max_}) && vecs % 7 == 0 && vecs / 7 == 64;
    }

    template <bool kUseMc>
    static auto nvls_cluster_kernel_impl(int top_k, bool trigger_after_push) {
        if (top_k == 16)
            return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_cluster<16, true, kUseMc>
                                      : moe_finalize_ar_rmsnorm_nvls_1shot_cluster<16, false, kUseMc>;
        return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_cluster<0, true, kUseMc>
                                  : moe_finalize_ar_rmsnorm_nvls_1shot_cluster<0, false, kUseMc>;
    }

    static auto nvls_cluster_kernel(int top_k, bool trigger_after_push, bool use_mc) {
        return use_mc ? nvls_cluster_kernel_impl<true>(top_k, trigger_after_push)
                      : nvls_cluster_kernel_impl<false>(top_k, trigger_after_push);
    }

    template <int kClusterSize, bool kUseMc>
    static auto nvls_cluster_n_kernel_impl(int top_k, bool trigger_after_push) {
        if (top_k == 16)
            return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n<16, true, kUseMc, kClusterSize>
                                      : moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n<16, false, kUseMc, kClusterSize>;
        return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n<0, true, kUseMc, kClusterSize>
                                  : moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n<0, false, kUseMc, kClusterSize>;
    }

    template <int kClusterSize>
    static auto nvls_cluster_n_kernel(int top_k, bool trigger_after_push, bool use_mc) {
        return use_mc ? nvls_cluster_n_kernel_impl<kClusterSize, true>(top_k, trigger_after_push)
                      : nvls_cluster_n_kernel_impl<kClusterSize, false>(top_k, trigger_after_push);
    }

    bool cluster4_finalize(int tokens, int hidden) const {
        return hidden == 3584 && cluster4_finalize_max_ > 0 && tokens > cluster_finalize_max_ &&
               tokens <= std::min({capacity_, kFinOneShot, cluster4_finalize_max_});
    }

    bool cluster2_finalize(int tokens, int hidden) const {
        const int lower = std::max(cluster_finalize_max_, cluster4_finalize_max_);
        return hidden == 3584 && cluster2_finalize_max_ > 0 && tokens > lower &&
               tokens <= std::min({capacity_, kFinOneShot, cluster2_finalize_max_});
    }

    cudaLaunchConfig_t cluster_n_config(int tokens, int cluster_size, int threads,
                                        cudaLaunchAttribute (&attrs)[2]) const {
        attrs[0] = launch_attrs_[0];
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {1, static_cast<unsigned>(cluster_size), 1};
        auto cfg = config(tokens);
        cfg.gridDim = dim3(tokens, cluster_size, 1);
        cfg.blockDim = dim3(threads, 1, 1);
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        return cfg;
    }

    template <int kClusterSize, int kThreads>
    int probe_cluster_n_max(int sms) {
        cudaLaunchAttribute attrs[2]{};
        const int cap = std::min(capacity_, kFinOneShot);
        auto cfg = cluster_n_config(cap, kClusterSize, kThreads, attrs);
        int max_active = std::numeric_limits<int>::max();
        for (int tk : {16, 0}) {
            for (bool ep : {false, true}) {
                for (bool mc : {false, true}) {
                    auto kernel = nvls_cluster_n_kernel<kClusterSize>(tk, ep, mc);
                    cudaFuncAttributes ka{};
                    C10_CUDA_CHECK(cudaFuncGetAttributes(&ka, kernel));
                    TORCH_CHECK(ka.localSizeBytes == 0,
                                "medium cluster finalize requires zero local-memory usage");
                    int max_c = 0, active = 0;
                    C10_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_c, kernel, &cfg));
                    if (max_c < kClusterSize) return 0;
                    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&active, kernel, &cfg));
                    max_active = std::min(max_active, active);
                }
            }
        }
        const int limit = std::min({cap, std::max(0, sms - 8) / kClusterSize, max_active});
        if (limit <= 0) return 0;
        for (int tk : {16, 0}) {
            for (bool ep : {false, true}) {
                for (bool mc : {false, true}) {
                    auto kernel = nvls_cluster_n_kernel<kClusterSize>(tk, ep, mc);
                    int blocks = 0;
                    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0));
                    TORCH_CHECK(limit * kClusterSize <= sms * blocks,
                                "medium cluster finalize exceeds resident capacity");
                }
            }
        }
        return limit;
    }

    bool row448_finalize(int tokens, int hidden) const {
        return hidden / 8 == 448 && tokens >= 1 && tokens > cluster_finalize_max_ &&
               tokens <= std::min({capacity_, kFinOneShot, 128}) && tokens <= grid_cap_;
    }

    bool row448_2row_finalize(int tokens, int hidden) const {
        return hidden / 8 == 448 && tokens > fin_one_shot_max_ &&
               tokens <= std::min(capacity_, kFinRow448OneShot) &&
               (tokens + 1) / 2 <= grid_cap_;
    }

    template <bool kUseMc>
    static auto nvls_row448_kernel_impl(int top_k, bool trigger_after_push) {
        if (top_k == 16)
            return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_row448<16, true, kUseMc>
                                      : moe_finalize_ar_rmsnorm_nvls_1shot_row448<16, false, kUseMc>;
        return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_row448<0, true, kUseMc>
                                  : moe_finalize_ar_rmsnorm_nvls_1shot_row448<0, false, kUseMc>;
    }

    static auto nvls_row448_kernel(int top_k, bool trigger_after_push, bool use_mc) {
        return use_mc ? nvls_row448_kernel_impl<true>(top_k, trigger_after_push)
                      : nvls_row448_kernel_impl<false>(top_k, trigger_after_push);
    }

    template <bool kUseMc>
    static auto nvls_row448_2row_kernel_impl(int top_k, bool trigger_after_push) {
        if (top_k == 16)
            return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row<16, true, kUseMc>
                                      : moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row<16, false, kUseMc>;
        return trigger_after_push ? moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row<0, true, kUseMc>
                                  : moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row<0, false, kUseMc>;
    }

    static auto nvls_row448_2row_kernel(int top_k, bool trigger_after_push, bool use_mc) {
        return use_mc ? nvls_row448_2row_kernel_impl<true>(top_k, trigger_after_push)
                      : nvls_row448_2row_kernel_impl<false>(top_k, trigger_after_push);
    }

    template <bool kUseMc>
    static auto front_kernel(bool fixed_vecs) {
        return fixed_vecs ? front_mxfp8_quant_allgather_nvls<kUseMc, 29>
                          : front_mxfp8_quant_allgather_nvls<kUseMc>;
    }

    template <bool kUseMc>
    static auto up_gemv_kernel_impl(int rows) {
        switch (rows) {
            case 1: return up_proj_gemv_push_bf16<1, 8, kUseMc>;
            case 2: return up_proj_gemv_push_bf16<2, 8, kUseMc>;
            default: return up_proj_gemv_push_bf16<0, 8, kUseMc>;
        }
    }

    static auto up_gemv_kernel(int rows, bool use_mc) {
        return use_mc ? up_gemv_kernel_impl<true>(rows) : up_gemv_kernel_impl<false>(rows);
    }

    template <int kThreads>
    static auto gather_kernel_impl(bool early_pdl, bool use_mc) {
        if (early_pdl)
            return use_mc ? allgather_add_bf16<kThreads, true, true>
                          : allgather_add_bf16<kThreads, false, true>;
        return use_mc ? allgather_add_bf16<kThreads, true, false>
                      : allgather_add_bf16<kThreads, false, false>;
    }

    static auto gather_kernel(int threads, bool early_pdl, bool use_mc) {
        return threads == kAgThreads ? gather_kernel_impl<kAgThreads>(early_pdl, use_mc)
                                    : gather_kernel_impl<kAgWideThreads>(early_pdl, use_mc);
    }

    cudaLaunchConfig_t cluster_config(int tokens, cudaLaunchAttribute (&attrs)[2]) const {
        attrs[0] = launch_attrs_[0];
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {1, 7, 1};
        auto cfg = config(tokens);
        cfg.gridDim = dim3(tokens, 7, 1);
        cfg.blockDim = dim3(64, 1, 1);
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        return cfg;
    }

    template <int NB>
    static auto attn_res_kernel_impl(bool gather, bool two_shot, int splits, bool single_cta) {
        if (single_cta) return nvls_attn_res_rmsnorm_1cta<NB>;
        if (gather)
            return splits > 1 ? nvls_attn_res_rmsnorm<NB, 1, true, false>
                              : nvls_attn_res_rmsnorm<NB, 2, true, false>;
        if (two_shot)
            return splits > 1 ? nvls_attn_res_rmsnorm<NB, 1, false, true>
                              : nvls_attn_res_rmsnorm<NB, 2, false, true>;
        return splits > 1 ? nvls_attn_res_rmsnorm<NB, 1, false, false>
                          : nvls_attn_res_rmsnorm<NB, 2, false, false>;
    }

    static auto attn_res_kernel(int nb, bool gather, bool two_shot, int splits, bool single_cta = false) {
#define ATTN_BANK(N) case N: return attn_res_kernel_impl<N>(gather, two_shot, splits, single_cta)
        switch (nb) {
            ATTN_BANK(1); ATTN_BANK(2); ATTN_BANK(3); ATTN_BANK(4);
            ATTN_BANK(5); ATTN_BANK(6); ATTN_BANK(7); ATTN_BANK(8);
            default: TORCH_CHECK(false, "invalid attention residual bank size");
        }
#undef ATTN_BANK
    }

    void initialize_gather(const at::Tensor& local, size_t offset) {
        ag_.capacity = capacity_;
        int blocks = 0, sms = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_.index()));
        for (bool early_pdl : {false, true}) {
            for (int threads : {kAgThreads, kAgWideThreads}) {
                for (bool use_mc : {false, true}) {
                    auto kernel = gather_kernel(threads, early_pdl, use_mc);
                    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
                    cudaFuncAttributes attrs{};
                    C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
                    TORCH_CHECK(attrs.localSizeBytes == 0,
                                "column AllGather requires a build with zero local-memory usage");
                    const int rows = threads == kAgThreads ? std::min(capacity_, 8) : capacity_;
                    const size_t max_recv = size_t(rows) * kPeers * (kMaxAgCols / 8);
                    const int vectors_per_cta = threads == kAgThreads ? 32 : threads;
                    const int max_grid = std::min(grid_cap_, int((max_recv + vectors_per_cta - 1) / vectors_per_cta));
                    TORCH_CHECK(max_grid <= sms * blocks,
                                "column AllGather grid exceeds resident capacity");
                }
            }
        }
        const size_t data_offset = GatherWorkspace::data_offset(capacity_);
        local.narrow(0, offset, data_offset).zero_();
        local.narrow(0, offset + data_offset, GatherWorkspace::bytes(capacity_) - data_offset)
            .view(at::kInt).fill_(static_cast<int32_t>(kBfEmpty));
    }

    static bool tensors_overlap(const at::Tensor& a, const at::Tensor& b) {
        const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
        const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
        return a.nbytes() && b.nbytes() && ap < bp + b.nbytes() && bp < ap + a.nbytes();
    }

    void validate_up_proj_gemv_push(const at::Tensor& x, const at::Tensor& weight) const {
        TORCH_CHECK(nvls_.mc, "up projection GEMV requires NVLS multicast");
        TORCH_CHECK(x.dim() == 2 && weight.dim() == 2,
                    "up projection GEMV requires two-dimensional input and weight");
        TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= std::min(capacity_, 8) &&
                    x.size(1) == kUpGemvK && weight.size(1) == kUpGemvK &&
                    weight.size(0) > 0 && weight.size(0) <= kMaxAgCols && weight.size(0) % 8 == 0,
                    "up projection GEMV requires 1 <= B <= min(capacity, 8), K == 3584 "
                    "and 0 < N_local <= 1024 divisible by eight");
        const int b = x.size(0), cols = weight.size(0);
        check(x, "input", device_, at::kBFloat16, {b, kUpGemvK}, 32);
        check(weight, "weight", device_, at::kBFloat16, {cols, kUpGemvK}, 32);
    }

    void validate_allgather_add_recv(const at::Tensor& addend, const at::Tensor& out,
                                     int cols) const {
        TORCH_CHECK(nvls_.mc, "up projection GEMV receive requires NVLS multicast");
        TORCH_CHECK(addend.dim() == 2 && out.dim() == 2,
                    "up projection GEMV receive requires two-dimensional addend and output");
        TORCH_CHECK(addend.size(0) >= 1 && addend.size(0) <= std::min(capacity_, 8) &&
                    cols > 0 && cols <= kMaxAgCols && cols % 8 == 0,
                    "up projection GEMV receive requires 1 <= B <= min(capacity, 8) "
                    "and 0 < N_local <= 1024 divisible by eight");
        const int b = addend.size(0);
        check(addend, "addend", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        check(out, "output", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        TORCH_CHECK(addend.data_ptr() == out.data_ptr() || !tensors_overlap(addend, out),
                    "up projection GEMV addend and output partially overlap");
    }

    void launch_up_proj_gemv_push(const at::Tensor& x, const at::Tensor& weight) const {
        const int b = x.size(0), cols = weight.size(0);
        c10::cuda::CUDAGuard guard(device_);
        auto cfg = config(b, cols / 8);
        cfg.blockDim = kUpGemvThreads;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, up_gemv_kernel(b, true), ag_,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const __nv_bfloat16*>(weight.data_ptr()), b));
    }

    void launch_allgather_add_recv(const at::Tensor& addend, const at::Tensor& out,
                                   int cols) const {
        const int b = addend.size(0);
        c10::cuda::CUDAGuard guard(device_);
        const size_t total_recv = size_t(b) * kPeers * (cols / 8);
        auto cfg = config(b, std::min(grid_cap_, int((total_recv + kAgRecvThreads - 1) / kAgRecvThreads)));
        cfg.blockDim = kAgRecvThreads;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mxfp4_decode::allgather_add_bf16_recv, ag_,
            static_cast<const __nv_bfloat16*>(addend.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()), b, cols));
    }

public:
    static size_t bytes(int capacity, int hidden) {
        TORCH_CHECK(capacity >= 1 && capacity <= 512 && hidden > 0 && hidden % (kPeers * 32) == 0,
                    "invalid eight-rank MoE IPC geometry");
        PeerWorkspace tmp{};
        return layout_peer_workspace(tmp, capacity, hidden, kGridCap);
    }

    static size_t multicast_bytes(int capacity, int hidden) {
        bytes(capacity, hidden);  // Validate the same public geometry.
        NvlsWorkspace ws{};
        return ws.layout(capacity, hidden);
    }

    MoeNvlinkIpcWorkspace(at::Tensor buffer, uintptr_t mc_ptr, int rank, int capacity,
                          int hidden, Epoch timeout_ns, std::vector<uintptr_t> peer_ptrs = {})
        : buffers_{buffer}, local_(buffer), capacity_(capacity), device_(at::kCUDA, c10::cuda::current_device()) {
        check_allocation_stream();
        configure_pdl();
        TORCH_CHECK(pdl_attrs_, "NVLS requires compute capability >= 9");
        TORCH_CHECK(mc_ptr && mc_ptr % alignof(NvlsSemaphores) == 0 && rank >= 0 && rank < kPeers && timeout_ns,
                    "invalid NVLS workspace");
        auto nbytes = multicast_bytes(capacity, hidden);
        check(buffer, "symmetric storage", device_, at::kByte, {int64_t(nbytes)}, alignof(NvlsSemaphores));
        nvls_.layout(capacity, hidden);
        ws_.hidden = hidden;
        nvls_.rank = rank;
        nvls_.timeout_ns = timeout_ns;
        nvls_.local = buffer.data_ptr<uint8_t>();
        nvls_.mc = reinterpret_cast<uint8_t*>(mc_ptr);
        if (!peer_ptrs.empty()) {
            TORCH_CHECK(peer_ptrs.size() == kPeers, "expected eight NVLS peer mappings");
            TORCH_CHECK(peer_ptrs[rank] == reinterpret_cast<uintptr_t>(buffer.data_ptr()),
                        "NVLS local peer mapping does not match symmetric storage");
            for (int r = 0; r < kPeers; ++r) {
                const auto p = peer_ptrs[r];
                TORCH_CHECK(p && p % alignof(NvlsSemaphores) == 0,
                            "NVLS peer mapping must be nonzero and semaphore-aligned");
                nvls_.peers[r] = reinterpret_cast<uint8_t*>(p);
            }
        }
        int sms;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_.index()));
        TORCH_CHECK(sms > 0, "NVLS requires a valid SM count");
        grid_cap_ = std::min(sms, kNvlsGrid);
        // Check maximum launch sizes before graph capture, including both top-k
        // specializations. Peer polling requires the whole grid resident.
        auto require_resident = [sms](auto kernel, int threads, size_t smem, int grid) {
            int blocks = 0;
            cudaFuncAttributes attrs{};
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
            TORCH_CHECK(attrs.localSizeBytes == 0,
                        "NVLS collectives require a build with zero local-memory usage");
            C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem));
            TORCH_CHECK(grid <= sms * blocks,
                        "NVLS grid exceeds resident capacity: grid=", grid,
                        ", resident=", sms * blocks, ", dynamic shared bytes=", smem);
        };
        const int front_grid = std::min(std::max(capacity_ * 4, 8), grid_cap_);
        for (bool fixed_vecs : {false, true}) {
            if (fixed_vecs && hidden != 3584) continue;
            const int threads = fixed_vecs ? kFront448Threads : kPeerThreads;
            for (auto kernel : {front_kernel<false>(fixed_vecs), front_kernel<true>(fixed_vecs)})
                require_resident(kernel, threads, front_peer_stride(hidden), front_grid);
        }
        for (bool early_pdl : {false, true}) {
            for (int threads : {kAgThreads, kAgWideThreads}) {
                const int rows = threads == kAgThreads ? std::min(capacity_, 8) : capacity_;
                const size_t max_recv = size_t(rows) * kPeers * (kMaxAgCols / 8);
                const int vectors_per_cta = threads == kAgThreads ? 32 : threads;
                const int max_grid = std::min(grid_cap_, int((max_recv + vectors_per_cta - 1) / vectors_per_cta));
                for (bool use_mc : {false, true})
                    require_resident(gather_kernel(threads, early_pdl, use_mc), threads, 0, max_grid);
            }
        }
        require_resident(mxfp4_decode::allgather_add_pull_bf16<kAgThreads>,
                         kAgThreads, 0, grid_cap_);
        require_resident(mxfp4_decode::up_proj_allgather_add_bf16, kPeerThreads, 0,
                         std::min(grid_cap_, std::min(capacity_, 32) * (kMaxAgCols / 8)));
        for (int rows : {1, 2, 3, 4, 8})
            for (bool use_mc : {false, true})
                require_resident(up_gemv_kernel(rows, use_mc), kUpGemvThreads, 0, kMaxAgCols / 8);
        require_resident(allgather_add_bf16_recv, kAgRecvThreads, 0,
                         std::min(grid_cap_, std::min(capacity_, 8) * kMaxAgCols / kAgRecvThreads));
        if (hidden == 3584) {
            cudaLaunchAttribute attrs[2]{};
            auto cfg = cluster_config(std::min(capacity_, kClusterMaxRows), attrs);
            int max_active_clusters = std::numeric_limits<int>::max();
            for (int top_k : {16, 0}) {
                for (bool early : {false, true}) {
                    for (bool use_mc : {false, true}) {
                        auto kernel = nvls_cluster_kernel(top_k, early, use_mc);
                        cudaFuncAttributes kernel_attrs{};
                        C10_CUDA_CHECK(cudaFuncGetAttributes(&kernel_attrs, kernel));
                        TORCH_CHECK(kernel_attrs.localSizeBytes == 0,
                                    "cluster finalize requires a build with zero local-memory usage");
                        int max_cluster = 0, clusters = 0;
                        C10_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_cluster, kernel, &cfg));
                        TORCH_CHECK(max_cluster >= 7, "finalize requires a seven-CTA cluster");
                        C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg));
                        TORCH_CHECK(clusters >= 1, "finalize requires resident clusters");
                        max_active_clusters = std::min(max_active_clusters, clusters);
                    }
                }
            }
            cluster_finalize_max_ = std::min({capacity_, kClusterMaxRows, max_active_clusters});
            for (int top_k : {16, 0})
                for (bool early : {false, true})
                    for (bool use_mc : {false, true})
                        require_resident(nvls_cluster_kernel(top_k, early, use_mc),
                                         64, 0, cluster_finalize_max_ * 7);
        }
        if (hidden == 3584) {
            cluster4_finalize_max_ = std::min(probe_cluster_n_max<4, 128>(sms), 32);
            cluster2_finalize_max_ = std::min(probe_cluster_n_max<2, 224>(sms), 64);
        }
        fin_one_shot_max_ = std::min({capacity_, kFinOneShot, grid_cap_, 128});
        if (row448_finalize(fin_one_shot_max_, hidden)) {
            for (int top_k : {16, 0})
                for (bool early : {false, true})
                    for (bool use_mc : {false, true})
                        require_resident(nvls_row448_kernel(top_k, early, use_mc),
                                         448, 0, fin_one_shot_max_);
        }
        const int max_2row = std::min(capacity_, kFinRow448OneShot);
        if (row448_2row_finalize(max_2row, hidden)) {
            for (int top_k : {16, 0})
                for (bool early : {false, true})
                    for (bool use_mc : {false, true}) {
                        auto kernel = nvls_row448_2row_kernel(top_k, early, use_mc);
                        cudaFuncAttributes ka{};
                        C10_CUDA_CHECK(cudaFuncGetAttributes(&ka, kernel));
                        TORCH_CHECK(ka.localSizeBytes == 0,
                                    "two-row one-shot finalize requires zero local-memory usage");
                        require_resident(kernel, 448, 0, (max_2row + 1) / 2);
                    }
        }
        for (int tokens = 1; tokens <= fin_one_shot_max_; ++tokens) {
            const FinOneShotConfig launch(tokens, hidden / 8, grid_cap_);
            for (int top_k : {16, 0})
                for (bool early : {false, true})
                    require_resident(nvls_one_shot_kernel(top_k, launch.threads, early),
                                     launch.threads, launch.smem, launch.grid);
        }
        if (capacity_ > fin_one_shot_max_) {
            const size_t smem = nvls_finalize_smem(capacity_);
            for (auto kernel : {moe_finalize_ar_rmsnorm_nvls_2shot<16>, moe_finalize_ar_rmsnorm_nvls_2shot<0>}) {
                int blocks = 0;
                C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks, kernel, kFin2ShotThreads, smem));
                TORCH_CHECK(blocks > 0, "two-shot finalize requires resident CTAs");
                fin_2shot_grid_ = std::min(fin_2shot_grid_, sms * blocks);
                require_resident(kernel, kFin2ShotThreads, smem,
                                 std::min(capacity_, fin_2shot_grid_));
            }
        }
        require_resident(nvls_allreduce_bf16<false>, kPeerThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<false, kPeerThreads, false, false>, kPeerThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<false, kArOneShotThreads, true, true>, kArOneShotThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<false, kArOneShotThreads, false, true>, kArOneShotThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<false, kPeerThreads, true, true>, kPeerThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<true>, kArThreads, 0, grid_cap_);
        require_resident(nvls_allreduce_bf16<true, kPeerThreads>, kPeerThreads, 0, grid_cap_);
        // Generic row geometries use <=448 threads and <=grid_cap_ CTAs.
        // Check the separate 896-thread small-row path for every bank size.
        for (int nb = 1; nb <= 8; ++nb) {
            for (bool gather : {false, true}) {
                for (int splits : {1, 2})
                    require_resident(attn_res_kernel(nb, gather, false, splits), 448, 0, grid_cap_);
            }
            for (int splits : {1, 2})
                require_resident(attn_res_kernel(nb, false, true, splits), 448, 0, grid_cap_);
            require_resident(attn_res_kernel(nb, false, false, 1, true),
                             896, 0, std::min(capacity_, 16));
        }
        // Phase counters and split-row partials must not be peer-mapped: only
        // the per-rank local CTAs access them. Semaphores remain symmetric.
        nvls_control_ = at::zeros({int64_t(sizeof(NvlsControl))}, buffer.options());
        nvls_.ctrl = reinterpret_cast<NvlsControl*>(nvls_control_.data_ptr<uint8_t>());
        nvls_control_.narrow(0, offsetof(NvlsControl, fin1_part_ss), sizeof(NvlsControl::fin1_part_ss))
            .view(at::kLong).fill_(static_cast<int64_t>(kFinPartEmpty));
        nvls_control_.narrow(0, offsetof(NvlsControl, attn_part), sizeof(NvlsControl::attn_part))
            .view(at::kLong).fill_(static_cast<int64_t>(kFinPartEmpty));
        nvls_control_.narrow(0, offsetof(NvlsControl, attn_ar_ready), sizeof(NvlsControl::attn_ar_ready))
            .view(at::kLong).fill_(static_cast<int64_t>(kFinPartEmpty));
        buffer.narrow(0, 0, sizeof(NvlsSemaphores)).zero_();
        auto init = [&](NvlsBuffer region, int32_t bits) {
            buffer.narrow(0, region.offset, kNvlsSlots * region.slot_bytes).view(at::kInt).fill_(bits);
        };
        init(nvls_.front, -1);
        init(nvls_.fin1, static_cast<int32_t>(kBfEmpty));
        init(nvls_.fin_full, static_cast<int32_t>(kBfEmpty));
        init(nvls_.ar1, static_cast<int32_t>(kBfEmpty));
        init(nvls_.ss, std::numeric_limits<int32_t>::min());
        ag_.rank = rank;
        ag_.timeout_ns = timeout_ns;
        for (int r = 0; r < kPeers; ++r)
            ag_.peers[r] = nvls_.peers[r] ? nvls_.peers[r] + nvls_.off_ag : nullptr;
        ag_.peers[rank] = nvls_.local + nvls_.off_ag;
        ag_.mc = nvls_.mc + nvls_.off_ag;
        initialize_gather(buffer, nvls_.off_ag);
        packed_rows_ = at::arange(capacity * 16, buffer.options().dtype(at::kInt));
    }

    MoeNvlinkIpcWorkspace(std::vector<at::Tensor> buffers, int rank, int capacity, int hidden, Epoch timeout_ns)
        : buffers_(std::move(buffers)), capacity_(capacity), device_(at::kCUDA, c10::cuda::current_device()) {
        check_allocation_stream();
        configure_pdl();
        TORCH_CHECK(buffers_.size() == kPeers && rank >= 0 && rank < kPeers, "expected eight peer mappings");
        auto nbytes = bytes(capacity, hidden);
        TORCH_CHECK(timeout_ns > 0, "IPC peer timeout must be positive");
        ws_.timeout_ns = timeout_ns;
        ws_.capacity = capacity;
        ws_.hidden = hidden;
        ws_.rank = rank;
        ws_.grid_cap = kGridCap;
        layout_peer_workspace(ws_, capacity, hidden, kGridCap);
        for (int r = 0; r < kPeers; ++r) {
            check(buffers_[r], "peer storage", device_, at::kByte, {int64_t(nbytes)}, 128);
            ws_.base[r] = buffers_[r].data_ptr<uint8_t>();
        }
        ag_.rank = rank;
        ag_.timeout_ns = timeout_ns;
        for (int r = 0; r < kPeers; ++r) ag_.peers[r] = ws_.base[r] + ws_.off_ag;
        grid_cap_ = ws_.grid_cap;
        initialize_gather(buffers_[rank], ws_.off_ag);
        packed_rows_ = at::arange(capacity * 16, buffers_[rank].options().dtype(at::kInt));
        // Guarantee all grid_cap CTAs fit concurrently on-chip with zero cooperative launch overhead.
        cudaDeviceProp props;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&props, device_.index()));
        int front_blocks = 0, one_blocks = 0, rs_blocks = 0;
        const size_t front_smem = front_peer_stride(hidden);
        const size_t one_smem = size_t(hidden / kPeers) * sizeof(__nv_bfloat16);
        const size_t rs_smem = size_t(kMaxRowsPerCta) * (hidden / kPeers) * sizeof(__nv_bfloat16);
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &front_blocks, front_mxfp8_quant_allgather, kPeerThreads, front_smem));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &one_blocks, moe_finalize_ar_rmsnorm_1shot<16>, kPeerThreads, one_smem));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &rs_blocks, moe_finalize_ar_rmsnorm_rs<16>, kPeerThreads, rs_smem));
        int resident_cap = props.multiProcessorCount * std::min({front_blocks, one_blocks, rs_blocks});
        TORCH_CHECK(ws_.grid_cap <= resident_cap,
                    "MoE peer grid exceeds resident SM capacity");
    }

    void front(const at::Tensor& x, const at::Tensor& valid, const at::Tensor& q, const at::Tensor& sf) const {
        int h = ws_.hidden, cols = h / kPeers;
        TORCH_CHECK(x.device() == device_ && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                    x.size(1) == cols && x.stride(1) == 1 && x.stride(0) >= cols &&
                    x.size(0) >= 1 && x.size(0) <= capacity_, "expected strided BF16 latent columns");
        const int b = x.size(0);
        TORCH_CHECK(valid.device() == device_ && valid.scalar_type() == at::kInt && valid.numel() == 1,
                    "num_valid_tokens must hold one CUDA int32");
        check(q, "latent_q", device_, at::kFloat8_e4m3fn, {b, h}, 16);
        check(sf, "latent_sf", device_, at::kByte, {b, h / 32});
        c10::cuda::CUDAGuard guard(device_);
        auto cfg = config(b, std::min(std::max(b * 4, 8), grid_cap_));
        cfg.dynamicSmemBytes = front_peer_stride(h);
        if (nvls_.mc) {
            const bool fixed_vecs = h == 3584 &&
                (reinterpret_cast<uintptr_t>(sf.data_ptr()) & 1) == 0;
            cfg.blockDim = fixed_vecs ? kFront448Threads : kPeerThreads;
            if (fixed_vecs && b <= 64)
                cfg.gridDim = std::min(std::max(b, 8), grid_cap_);
            const bool has_peers = nvls_.peers[0] != nullptr;
            const bool use_mc = !(has_peers && b <= 8);
            auto kernel = use_mc ? front_kernel<true>(fixed_vecs) : front_kernel<false>(fixed_vecs);
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_,
                static_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), b, valid.data_ptr<int>(),
                static_cast<uint8_t*>(q.data_ptr()), sf.data_ptr<uint8_t>()));
            return;
        }
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, front_mxfp8_quant_allgather, ws_,
            static_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), b, valid.data_ptr<int>(),
            static_cast<uint8_t*>(q.data_ptr()), sf.data_ptr<uint8_t>()));
    }

    void check_finalize(at::Device device, int tokens, int hidden,
                        const at::Tensor& weight, const at::Tensor& out) const {
        TORCH_CHECK(device == device_ && hidden == ws_.hidden && tokens > 0 && tokens <= capacity_,
                    "IPC plan geometry mismatch");
        check(weight, "norm weight", device, at::kBFloat16, {hidden});
        TORCH_CHECK(out.dim() == 2 && (out.size(1) == hidden / kPeers || out.size(1) == hidden),
                    "finalize output must be [tokens, hidden/8] or [tokens, hidden]");
        check(out, "normalized output", device, at::kBFloat16, {tokens, out.size(1)}, 16);
    }

    void finalize(Params p, int tokens, const at::Tensor& weight, float eps, const at::Tensor& out,
                  bool trigger_after_push = false) const {
        TORCH_CHECK(std::isfinite(eps) && eps > 0.f, "finalize epsilon must be finite and positive");
        const auto output = reinterpret_cast<uintptr_t>(out.data_ptr());
        auto overlaps_output = [&](const void* ptr, size_t bytes) {
            const auto input = reinterpret_cast<uintptr_t>(ptr);
            return bytes && output < input + bytes && input < output + out.nbytes();
        };
        TORCH_CHECK(!overlaps_output(weight.data_ptr(), weight.nbytes()) &&
                    !overlaps_output(p.gemm2_out, size_t(p.routes) * p.hidden * sizeof(__nv_bfloat16)) &&
                    !overlaps_output(p.scores, size_t(tokens) * p.top_k * sizeof(float)) &&
                    !overlaps_output(p.expanded_idx, size_t(tokens) * p.top_k * sizeof(int)),
                    "finalize output overlaps an input");
        const bool full_out = out.size(1) == p.hidden;
        auto cfg = config(tokens, std::min(tokens, kNvlsGrid));
        const auto* wptr = static_cast<const __nv_bfloat16*>(weight.data_ptr());
        auto* optr = static_cast<__nv_bfloat16*>(out.data_ptr());
        const bool has_peers = nvls_.peers[0] != nullptr;
        const bool use_mc_small = !has_peers;
        if (nvls_.mc) {
            const bool pdl_cluster4_override = trigger_after_push && p.hidden == 3584 &&
                cluster4_finalize_max_ > 0 && tokens > 12 &&
                tokens <= std::min({capacity_, kFinOneShot, cluster4_finalize_max_});
            if (pdl_cluster4_override) {
                cudaLaunchAttribute attrs[2]{};
                auto cluster_cfg = cluster_n_config(tokens, 4, 128, attrs);
                const bool use_mc_c4 = tokens <= 16 ? use_mc_small : true;
                auto kernel = nvls_cluster_n_kernel<4>(p.top_k, trigger_after_push, use_mc_c4);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cluster_cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            if (cluster_finalize(tokens, p.hidden)) {
                cudaLaunchAttribute attrs[2]{};
                auto cluster_cfg = cluster_config(tokens, attrs);
                auto kernel = nvls_cluster_kernel(p.top_k, trigger_after_push, use_mc_small);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cluster_cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            if (cluster4_finalize(tokens, p.hidden)) {
                cudaLaunchAttribute attrs[2]{};
                auto cluster_cfg = cluster_n_config(tokens, 4, 128, attrs);
                const bool use_mc_c4 = tokens <= 16 ? use_mc_small : true;
                auto kernel = nvls_cluster_n_kernel<4>(p.top_k, trigger_after_push, use_mc_c4);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cluster_cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            if (cluster2_finalize(tokens, p.hidden)) {
                cudaLaunchAttribute attrs[2]{};
                auto cluster_cfg = cluster_n_config(tokens, 2, 224, attrs);
                auto kernel = nvls_cluster_n_kernel<2>(p.top_k, trigger_after_push, true);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cluster_cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            if (row448_finalize(tokens, p.hidden)) {
                cfg.gridDim = tokens;
                cfg.blockDim = 448;
                auto kernel = nvls_row448_kernel(p.top_k, trigger_after_push, true);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            if (row448_2row_finalize(tokens, p.hidden)) {
                cfg.gridDim = (tokens + 1) / 2;
                cfg.blockDim = 448;
                auto kernel = nvls_row448_2row_kernel(p.top_k, trigger_after_push, true);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
                return;
            }
            const bool one_shot = tokens <= fin_one_shot_max_;
            cfg.dynamicSmemBytes = nvls_finalize_smem(tokens);
            if (one_shot) {
                const FinOneShotConfig launch(tokens, p.hidden / 8, grid_cap_);
                cfg.gridDim = launch.grid;
                cfg.blockDim = launch.threads;
                auto kernel = nvls_one_shot_kernel(p.top_k, launch.threads, trigger_after_push);
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, p, wptr, eps, optr,
                                                 tokens, full_out, launch.splits));
                return;
            }
            cfg.gridDim = std::min(tokens, fin_2shot_grid_);
            cfg.blockDim = kFin2ShotThreads;
            auto kernel = p.top_k == 16 ? moe_finalize_ar_rmsnorm_nvls_2shot<16>
                                        : moe_finalize_ar_rmsnorm_nvls_2shot<0>;
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out));
            return;
        }
        if (tokens <= kOneShotMaxTokens) {
            cfg.dynamicSmemBytes = size_t(p.hidden / kPeers) * sizeof(__nv_bfloat16);
            if (p.top_k == 16) {
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_finalize_ar_rmsnorm_1shot<16>, ws_, p, wptr, eps, optr, tokens, full_out));
            } else {
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_finalize_ar_rmsnorm_1shot<0>, ws_, p, wptr, eps, optr, tokens, full_out));
            }
        } else {
            const int rows_per_cta = (tokens + int(cfg.gridDim.x) - 1) / int(cfg.gridDim.x);
            cfg.dynamicSmemBytes = size_t(rows_per_cta) * (p.hidden / kPeers) * sizeof(__nv_bfloat16);
            if (p.top_k == 16) {
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_finalize_ar_rmsnorm_rs<16>, ws_, p, wptr, eps, optr, tokens, full_out));
            } else {
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_finalize_ar_rmsnorm_rs<0>, ws_, p, wptr, eps, optr, tokens, full_out));
            }
        }
    }
    // The standalone collective accepts projected rows already in token/top-k
    // order. Plan::run_routed instead supplies its compact expert row map.
    void finalize_packed(const at::Tensor& projected, const at::Tensor& scores,
                         const at::Tensor& weight, float eps, const at::Tensor& out,
                         bool trigger_after_push = false) const {
        TORCH_CHECK(projected.dim() == 3 && projected.size(0) > 0 && projected.size(0) <= capacity_,
                    "expected projected [tokens, 16, hidden]");
        const int b = projected.size(0), h = ws_.hidden;
        check(projected, "projected", device_, at::kBFloat16, {b, 16, h}, 16);
        check(scores, "scores", device_, at::kFloat, {b, 16});
        check_finalize(device_, b, h, weight, out);
        c10::cuda::CUDAGuard guard(device_);
        Params p{};
        p.hidden = h;
        p.top_k = 16;
        p.routes = b * 16;
        p.gemm2_out = static_cast<__nv_bfloat16*>(projected.data_ptr());
        p.expanded_idx = packed_rows_.data_ptr<int>();
        p.scores = scores.data_ptr<float>();
        finalize(p, b, weight, eps, out, trigger_after_push);
    }

    void validate_up_pull(int slot, int rows, int cols) const {
        TORCH_CHECK(nvls_.mc, "pull AllGather requires NVLS multicast");
        TORCH_CHECK(slot == 0 || slot == 1, "pull AllGather slot must be zero or one");
        TORCH_CHECK(rows >= 1 && rows <= capacity_ && cols > 0 &&
                    cols <= kMaxAgCols && cols % 8 == 0,
                    "pull AllGather requires rows within capacity and columns divisible by eight, at most 1024");
    }

    at::Tensor up_pull_buffer(int slot, int rows, int cols) const {
        validate_up_pull(slot, rows, cols);
        return local_.narrow(0, nvls_.ag_pull.offset + size_t(slot) * nvls_.ag_pull.slot_bytes,
                            size_t(rows) * cols * sizeof(__nv_bfloat16))
            .view(at::kBFloat16).view({rows, cols});
    }

    void allgather_add_pull_bf16(int slot, const at::Tensor& addend,
                                const at::Tensor& out, int cols) const {
        TORCH_CHECK(addend.dim() == 2 && addend.size(0) <= capacity_,
                    "pull AllGather addend must be a matrix within capacity");
        const int rows = addend.size(0);
        validate_up_pull(slot, rows, cols);
        for (int peer = 0; peer < kPeers; ++peer)
            TORCH_CHECK(nvls_.peers[peer], "pull AllGather requires all peer mappings");
        check(addend, "addend", device_, at::kBFloat16, {rows, kPeers * cols}, 16);
        check(out, "output", device_, at::kBFloat16, {rows, kPeers * cols}, 16);
        auto overlaps = [](const at::Tensor& a, const at::Tensor& b) {
            const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
            const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
            return a.nbytes() && b.nbytes() && ap < bp + b.nbytes() && bp < ap + a.nbytes();
        };
        TORCH_CHECK(!overlaps(local_, out) && !overlaps(local_, addend),
                    "pull AllGather tensors overlap symmetric storage");
        TORCH_CHECK(addend.data_ptr() == out.data_ptr() || !overlaps(addend, out),
                    "pull AllGather addend and output partially overlap");
        c10::cuda::CUDAGuard guard(device_);
        const size_t count = size_t(rows) * kPeers * (cols / 8);
        const int blocks = std::min(grid_cap_, int((count + kAgThreads - 1) / kAgThreads));
        auto cfg = config(rows, blocks);
        cfg.blockDim = kAgThreads;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mxfp4_decode::allgather_add_pull_bf16<kAgThreads>,
            nvls_, slot, static_cast<const __nv_bfloat16*>(addend.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()), rows, cols));
    }

    void allgather_add(const at::Tensor& local_slice, const at::Tensor& addend,
                       const at::Tensor& out, bool wait_shared_done = false) const {
        TORCH_CHECK(local_slice.dim() == 2 && local_slice.size(0) <= capacity_ &&
                    local_slice.size(1) > 0 && local_slice.size(1) <= kMaxAgCols &&
                    local_slice.size(1) % 8 == 0,
                    "column AllGather requires [B, H_local], B <= max_tokens, "
                    "0 < H_local <= max_ag_cols (1024), divisible by eight");
        const int b = local_slice.size(0), cols = local_slice.size(1);
        check(local_slice, "local slice", device_, at::kBFloat16, {b, cols}, 16);
        check(addend, "addend", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        check(out, "output", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        auto overlaps = [](const at::Tensor& a, const at::Tensor& b) {
            const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
            const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
            return a.nbytes() && b.nbytes() && ap < bp + b.nbytes() && bp < ap + a.nbytes();
        };
        TORCH_CHECK(!overlaps(local_slice, out), "column AllGather local slice overlaps output");
        TORCH_CHECK(addend.data_ptr() == out.data_ptr() || !overlaps(addend, out),
                    "column AllGather addend and output partially overlap");
        c10::cuda::CUDAGuard guard(device_);
        const int rows = std::max(b, 1), vecs = b ? cols / 8 : 1;
        const size_t total_recv = size_t(rows) * kPeers * vecs;
        const bool early_pdl = b > 0;
        const int threads = b <= 8 ? kAgThreads : kAgWideThreads;
        const int vectors_per_cta = threads == kAgThreads ? 32 : threads;
        const int blocks = std::max(1, int((total_recv + vectors_per_cta - 1) / vectors_per_cta));
        // For b >= 128 under GPU-side shared sync, launch polled allgather_add as
        // 2-SM clusters up to grid_cap_ - 24 (124 SMs on SM103) so every cluster
        // occupies an intact TPC SM-pair and leaves >=12 intact 2-SM pairs (24 SMs)
        // free for concurrent 2-SM-cluster cuBLASLt GEMMs and shared-expert AllReduce.
        // For b < 128, keep single-SM grid_cap_ - 16 (132 SMs on SM103) so small-B
        // allgather avoids 2-SM cluster overhead and runs 1 vector/thread at B=16.
        const bool use_cluster_ag = wait_shared_done && b >= 128;
        const int ag_grid_cap = use_cluster_ag
            ? std::max(2, ((grid_cap_ - 24) / 2) * 2)
            : (wait_shared_done
                ? std::max(1, grid_cap_ - 16)
                : grid_cap_);
        int grid = std::min(blocks, ag_grid_cap);
        if (use_cluster_ag && grid >= 2) {
            grid = (grid / 2) * 2;
        }
        auto cfg = config(1, grid);
        cfg.blockDim = threads;
        // Unicast also uses a flat vector grid rather than one CTA per row.
        cfg.gridDim = grid;
        cudaLaunchAttribute ag_attrs[2]{};
        if (use_cluster_ag && grid >= 2) {
            int n_attrs = 0;
            if (pdl_attrs_ > 0) ag_attrs[n_attrs++] = launch_attrs_[0];
            ag_attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
            ag_attrs[n_attrs].val.clusterDim = {2, 1, 1};
            ++n_attrs;
            cfg.attrs = ag_attrs;
            cfg.numAttrs = n_attrs;
        } else {
            // This collective has no grid/cluster barrier; cooperative launches
            // would prevent overlap with the adjacent PDL producer and consumer.
            cfg.numAttrs = pdl_attrs_;
        }
        const bool use_mc = ag_.mc != nullptr && !(ag_.peers[0] != nullptr && b <= 8);
        TORCH_CHECK(!wait_shared_done || nvls_.ctrl != nullptr,
                    "wait_shared_done requires an NVLS control block");
        uint32_t* ar_seq = wait_shared_done ? &nvls_.ctrl->shared_ar_seq : nullptr;
        uint32_t* ag_seq = wait_shared_done ? &nvls_.ctrl->shared_ag_seq : nullptr;
        auto kernel = gather_kernel(threads, early_pdl, use_mc);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ag_,
            static_cast<const __nv_bfloat16*>(local_slice.data_ptr()),
            static_cast<const __nv_bfloat16*>(addend.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()), b, cols, ar_seq, ag_seq));
    }

    void up_proj_allgather_add_bf16(const at::Tensor& x, const at::Tensor& weight,
                                   const at::Tensor& addend, const at::Tensor& out) const {
        TORCH_CHECK(nvls_.mc, "fused up projection requires NVLS multicast");
        TORCH_CHECK(x.dim() == 2 && weight.dim() == 2,
                    "fused up projection requires two-dimensional input and weight");
        TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= std::min(capacity_, 32) &&
                    x.size(1) > 0 && x.size(1) % 64 == 0 &&
                    x.size(1) <= std::numeric_limits<int>::max() - kUpProjTileK &&
                    weight.size(1) == x.size(1) && weight.size(0) > 0 &&
                    weight.size(0) <= kMaxAgCols && weight.size(0) % 8 == 0,
                    "fused up projection requires 1 <= B <= min(capacity, 32), "
                    "positive K divisible by 64 and 0 < N_local <= 1024 divisible by eight");
        const int b = x.size(0), k = x.size(1), cols = weight.size(0);
        check(x, "input", device_, at::kBFloat16, {b, k}, 16);
        check(weight, "weight", device_, at::kBFloat16, {cols, k}, 16);
        check(addend, "addend", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        check(out, "output", device_, at::kBFloat16, {b, kPeers * cols}, 16);
        auto overlaps = [](const at::Tensor& a, const at::Tensor& b) {
            const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
            const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
            return ap < bp + b.nbytes() && bp < ap + a.nbytes();
        };
        TORCH_CHECK(!overlaps(x, out) && !overlaps(weight, out),
                    "fused up projection input or weight overlaps output");
        TORCH_CHECK(addend.data_ptr() == out.data_ptr() || !overlaps(addend, out),
                    "fused up projection addend and output partially overlap");
        c10::cuda::CUDAGuard guard(device_);
        auto cfg = config(b, std::min(grid_cap_, b * (cols / 8)));
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mxfp4_decode::up_proj_allgather_add_bf16, ag_,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const __nv_bfloat16*>(weight.data_ptr()),
            static_cast<const __nv_bfloat16*>(addend.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()), b, cols, k));
    }

    // Push local up-projection columns over NVLS without advancing the gather phase.
    // The caller must pair this with allgather_add_bf16_recv on the same stream.
    void up_proj_gemv_push(const at::Tensor& x, const at::Tensor& weight) const {
        validate_up_proj_gemv_push(x, weight);
        launch_up_proj_gemv_push(x, weight);
    }

    // Receive pushed up-projection columns over NVLS, add addend, and retire the phase.
    // The caller joins any separate stream producing addend before this launch.
    void allgather_add_recv(const at::Tensor& addend, const at::Tensor& out, int cols) const {
        validate_allgather_add_recv(addend, out, cols);
        launch_allgather_add_recv(addend, out, cols);
    }

    // The caller joins any separate stream producing addend before this launch.
    void up_proj_gemv_allgather_add_bf16(const at::Tensor& x, const at::Tensor& weight,
                                        const at::Tensor& addend, const at::Tensor& out) const {
        validate_up_proj_gemv_push(x, weight);
        const int b = x.size(0), cols = weight.size(0);
        TORCH_CHECK(addend.dim() == 2 && addend.size(0) == b,
                    "up projection GEMV addend row count must match input");
        validate_allgather_add_recv(addend, out, cols);
        TORCH_CHECK(!tensors_overlap(x, out) && !tensors_overlap(weight, out),
                    "up projection GEMV input or weight overlaps output");
        launch_up_proj_gemv_push(x, weight);
        launch_allgather_add_recv(addend, out, cols);
    }

    void attn_res(bool gather, const at::Tensor& input,
                  const std::optional<at::Tensor>& addend,
                  const std::optional<at::Tensor>& prefix, const at::Tensor& bank,
                  const at::Tensor& cw, const at::Tensor& weight,
                  double res_eps, double norm_eps, const at::Tensor& out,
                  const std::optional<at::Tensor>& prefix_out, bool write_prefix_out) const {
        TORCH_CHECK(nvls_.mc, "fused attention residual collectives require NVLS multicast");
        TORCH_CHECK(input.dim() == 2 && bank.dim() == 3 && out.dim() == 2,
                    "expected input/output matrices and a three-dimensional residual bank");
        const int b = input.size(0), h = out.size(1), nb = bank.size(1);
        TORCH_CHECK(b > 0 && b <= capacity_ && h > 0 && h <= kResidualHidden && h % 64 == 0,
                    "fused attention residual requires 0 < B <= capacity and H <= 7168 divisible by 64");
        TORCH_CHECK(nb >= 1 && nb <= 8, "fused attention residual bank requires 1..8 rows");
        TORCH_CHECK(std::isfinite(float(res_eps)) && float(res_eps) > 0 &&
                    std::isfinite(float(norm_eps)) && float(norm_eps) > 0,
                    "attention residual epsilons must be finite and positive");
        check(input, "collective input", device_, at::kBFloat16, {b, gather ? h / kPeers : h}, 16);
        check(out, "normalized output", device_, at::kBFloat16, {b, h}, 16);
        check(cw, "score weight", device_, at::kFloat, {h}, 16);
        check(weight, "norm weight", device_, at::kBFloat16, {h}, 16);
        TORCH_CHECK(bank.device() == device_ && bank.scalar_type() == at::kBFloat16 &&
                    bank.size(0) == b && bank.size(2) == h && bank.stride(2) == 1 &&
                    bank.stride(1) >= h && bank.stride(1) % 8 == 0 &&
                    bank.stride(0) >= (nb - 1) * bank.stride(1) + h && bank.stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(bank.data_ptr()) % 16 == 0,
                    "residual bank requires aligned, nonoverlapping BF16 rows on the workspace device");
        auto check_rows = [&](const at::Tensor& t, const char* name) {
            TORCH_CHECK(t.device() == device_ && t.scalar_type() == at::kBFloat16 &&
                        t.dim() == 2 && t.size(0) == b && t.size(1) == h && t.stride(1) == 1 &&
                        t.stride(0) >= h && t.stride(0) % 8 == 0 &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                        name, " requires aligned, nonoverlapping BF16 rows on the workspace device");
        };
        if (prefix) check_rows(*prefix, "prefix");
        if (gather) {
            TORCH_CHECK(addend.has_value(), "gather requires an addend");
            check(*addend, "addend", device_, at::kBFloat16, {b, h}, 16);
        }
        if (write_prefix_out) {
            TORCH_CHECK(prefix_out.has_value(), "prefix_out is required when writing the prefix");
            check_rows(*prefix_out, "prefix_out");
        }
        // Permit the boundary snapshot in the first unused bank column, but
        // reject writes into active bank rows or the normalized output.
        auto overlaps = [](uintptr_t a, size_t an, uintptr_t b, size_t bn) {
            return a < b + bn && b < a + an;
        };
        const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
        auto extent = [](const at::Tensor& t) {
            return size_t((t.size(0) - 1) * t.stride(0) + (t.dim() == 1 ? 1 : t.size(1))) * t.element_size();
        };
        auto check_input_alias = [&](const at::Tensor& t, bool is_prefix) {
            const auto address = reinterpret_cast<uintptr_t>(t.data_ptr());
            TORCH_CHECK(!overlaps(address, extent(t), out_begin, out.nbytes()),
                        "norm_out must not overlap collective inputs or weights");
            if (write_prefix_out) {
                const bool exact_prefix = is_prefix && t.data_ptr() == prefix_out->data_ptr() &&
                                          t.strides() == prefix_out->strides();
                TORCH_CHECK(exact_prefix || !overlaps(address, extent(t),
                            reinterpret_cast<uintptr_t>(prefix_out->data_ptr()), extent(*prefix_out)),
                            "prefix_out may only alias the exact prefix input or an unused bank column");
            }
        };
        check_input_alias(input, false);
        check_input_alias(cw, false);
        check_input_alias(weight, false);
        if (gather) check_input_alias(*addend, false);
        if (prefix) check_input_alias(*prefix, true);
        for (int row = 0; row < b; ++row) {
            const auto pref_begin = write_prefix_out ? reinterpret_cast<uintptr_t>(prefix_out->data_ptr()) +
                row * prefix_out->stride(0) * 2 : 0;
            TORCH_CHECK(!write_prefix_out || !overlaps(pref_begin, h * 2, out_begin, out.nbytes()),
                        "prefix_out overlaps norm_out");
            for (int r = 0; r < nb; ++r) {
                const auto bank_begin = reinterpret_cast<uintptr_t>(bank.data_ptr()) +
                    (row * bank.stride(0) + r * bank.stride(1)) * 2;
                TORCH_CHECK(!overlaps(bank_begin, h * 2, out_begin, out.nbytes()),
                            "norm_out overlaps the active residual bank");
                if (write_prefix_out) {
                    const auto first = reinterpret_cast<uintptr_t>(prefix_out->data_ptr());
                    const auto stride = prefix_out->stride(0) * 2;
                    const int64_t candidate = bank_begin >= first ? (bank_begin - first) / stride : 0;
                    for (int64_t p = std::max<int64_t>(0, candidate - 1); p <= std::min<int64_t>(b - 1, candidate + 1); ++p)
                        TORCH_CHECK(!overlaps(first + p * stride, h * 2, bank_begin, h * 2),
                                    "prefix_out overlaps the active residual bank");
                }
            }
        }
        const bool two_shot = !gather && size_t(b) * h * sizeof(__nv_bfloat16) > kArOneShotBytes;
        const AttnResConfig launch(b, h / 8, nb, grid_cap_);
        AttnResParams p{};
        p.input = static_cast<const __nv_bfloat16*>(input.data_ptr());
        p.addend = gather ? static_cast<const __nv_bfloat16*>(addend->data_ptr()) : nullptr;
        p.prefix = prefix ? static_cast<const __nv_bfloat16*>(prefix->data_ptr()) : nullptr;
        p.prefix_stride_tok = prefix ? prefix->stride(0) : 0;
        p.bank = static_cast<const __nv_bfloat16*>(bank.data_ptr());
        p.bank_stride_tok = bank.stride(0);
        p.bank_stride_row = bank.stride(1);
        p.cw = cw.data_ptr<float>();
        p.weight = static_cast<const __nv_bfloat16*>(weight.data_ptr());
        p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
        p.prefix_out = write_prefix_out ? static_cast<__nv_bfloat16*>(prefix_out->data_ptr()) : nullptr;
        p.prefix_out_stride_tok = write_prefix_out ? prefix_out->stride(0) : 0;
        p.tokens = b; p.hidden = h; p.splits = launch.splits;
        p.res_eps = float(res_eps); p.norm_eps = float(norm_eps);
        c10::cuda::CUDAGuard guard(device_);
        const bool single_cta = !gather && !two_shot && h == 7168 && b <= 16;
        auto cfg = config(1, single_cta ? b : launch.grid);
        cfg.blockDim = single_cta ? 896 : launch.threads;
        auto kernel = attn_res_kernel(nb, gather, two_shot, launch.splits, single_cta);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, ag_, p));
    }

    void ar_attn_res_rmsnorm(const at::Tensor& partial, const std::optional<at::Tensor>& prefix,
                           const at::Tensor& bank, const at::Tensor& cw, const at::Tensor& weight,
                           double res_eps, double norm_eps, const at::Tensor& out,
                           const std::optional<at::Tensor>& prefix_out, bool write_prefix_out) const {
        attn_res(false, partial, std::nullopt, prefix, bank, cw, weight,
                 res_eps, norm_eps, out, prefix_out, write_prefix_out);
    }

    void allgather_add_attn_res_rmsnorm(const at::Tensor& local_slice, const at::Tensor& addend,
                           const std::optional<at::Tensor>& prefix,
                           const at::Tensor& bank, const at::Tensor& cw, const at::Tensor& weight,
                           double res_eps, double norm_eps, const at::Tensor& out,
                           const std::optional<at::Tensor>& prefix_out, bool write_prefix_out) const {
        attn_res(true, local_slice, addend, prefix, bank, cw, weight,
                 res_eps, norm_eps, out, prefix_out, write_prefix_out);
    }

    void all_reduce(const at::Tensor& x, const at::Tensor& out, int max_ctas = 0,
                    bool signal_shared_done = false) const {
        TORCH_CHECK(max_ctas >= 0, "max_ctas must be nonnegative");
        TORCH_CHECK(nvls_.mc, "BF16 NVLS AllReduce requires multicast support");
        TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.numel() % 8 == 0 &&
                    x.numel() <= int64_t(capacity_) * kResidualHidden,
                    "expected a 2D or 3D BF16 tensor within workspace capacity, divisible by eight");
        check(x, "input", device_, at::kBFloat16, x.sizes());
        check(out, "output", device_, at::kBFloat16, x.sizes());
        auto input = reinterpret_cast<uintptr_t>(x.data_ptr()), output = reinterpret_cast<uintptr_t>(out.data_ptr());
        TORCH_CHECK(input == output || std::max(input, output) - std::min(input, output) >= x.nbytes(),
                    "AllReduce input and output partially overlap");
        c10::cuda::CUDAGuard guard(device_);
        const bool has_peers = nvls_.peers[0] != nullptr;
        const int vecs = x.numel() / 8;
        const size_t one_shot_limit = max_ctas > 0 ? kCoResArOneShotBytes : kArOneShotBytes;
        const bool one_shot = x.nbytes() <= one_shot_limit;
        const bool early_pdl = one_shot && max_ctas == 0;
        const bool use_mc = !(has_peers && one_shot && x.nbytes() <= size_t(16) * kResidualHidden * 2);
        const int threads = max_ctas == 0 && vecs <= 16 * (kResidualHidden / 8)
            ? kArOneShotThreads : kPeerThreads;
        auto cfg = config(1);
        if (one_shot) {
            const int blocks = threads == kArOneShotThreads ? std::max(1, (vecs + 31) / 32)
                                                           : std::max(1, (vecs + threads - 1) / threads);
            const int cap = max_ctas > 0 ? std::min(grid_cap_, max_ctas) : grid_cap_;
            cfg.blockDim = threads;
            cfg.gridDim = std::min(blocks, cap);
        } else if (max_ctas > 0) {
            cfg.blockDim = kArThreads;
            cfg.gridDim = std::min(grid_cap_, max_ctas);
        } else {
            cfg.blockDim = kPeerThreads;
            const int target_blocks = std::max(32, (vecs / kPeers + 31) / 32);
            cfg.gridDim = std::min(grid_cap_, target_blocks);
        }
        auto kernel = early_pdl ? (threads == kArOneShotThreads
                                      ? (use_mc ? nvls_allreduce_bf16<false, kArOneShotThreads, true, true>
                                                : nvls_allreduce_bf16<false, kArOneShotThreads, false, true>)
                                      : nvls_allreduce_bf16<false, kPeerThreads, true, true>)
                            : one_shot ? (use_mc ? nvls_allreduce_bf16<false>
                                                 : nvls_allreduce_bf16<false, kPeerThreads, false, false>)
                            : max_ctas > 0 ? nvls_allreduce_bf16<true, kArThreads>
                                           : nvls_allreduce_bf16<true, kPeerThreads>;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, nvls_, static_cast<const __nv_bfloat16*>(x.data_ptr()),
                                          static_cast<__nv_bfloat16*>(out.data_ptr()), vecs, signal_shared_done));
    }

};

using Encoder = PFN_cuTensorMapEncodeTiled_v12000;

Encoder tensor_map_encoder() {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
    TORCH_CHECK(status == cudaDriverEntryPointSuccess && fn,
                "TMA encoder unavailable");
    return reinterpret_cast<Encoder>(fn);
}

CUtensorMap tensor_map(Encoder encode, const at::Tensor& tensor,
                       CUtensorMapDataType type, int width, int rows,
                       int stride_bytes, unsigned box_rows,
                       CUtensorMapL2promotion promotion) {
    const cuuint64_t shape[] = {cuuint64_t(width), cuuint64_t(rows)};
    const cuuint64_t stride[] = {cuuint64_t(stride_bytes)};
    const cuuint32_t box[] = {128, box_rows}, step[] = {1, 1};
    CUtensorMap map{};
    auto result = encode(&map, type, 2, tensor.data_ptr(), shape, stride, box, step,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                         promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result == CUDA_SUCCESS,
                "MXFP4 tensor map encoding failed: ", int(result));
    return map;
}

bool use_tile8(int tokens, int local) {
    return tokens <= 16 || (local > 128 && tokens <= 64);
}

bool use_tile16(int tokens, int local) {
    return tokens <= 32 || (local <= 128 && tokens <= 64);
}

int token_word_bucket(int tokens) {
    if (tokens <= 64) return 2;
    if (tokens <= 128) return 4;
    if (tokens <= 256) return 8;
    return 16;
}

class Plan;

struct Workspace {
    const Plan* route_owner = nullptr;
    const int* route_ids = nullptr;
    int route_tokens = 0;
    const Plan* gemm_owner = nullptr;
    const int* gemm_ids = nullptr;
    const float* gemm_scores = nullptr;
    int gemm_tokens = 0;
    at::Device device;
    int num_experts, top_k, hidden, inter, max_tokens, max_v;
    at::Tensor state_, vinfo_, token_bits_, expanded_, act_, sf_, projected_;
    CUtensorMap act8_{}, act16_{}, act32_{};

    Workspace(int device_index, int num_experts_in, int top_k_in, int hidden_in,
              int inter_in, int max_tokens_in)
        : device(at::kCUDA, device_index),
          num_experts(num_experts_in),
          top_k(top_k_in),
          hidden(hidden_in),
          inter(inter_in),
          max_tokens(max_tokens_in) {
        c10::cuda::CUDAGuard guard(device);
        cudaStreamCaptureStatus capture;
        C10_CUDA_CHECK(
            cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &capture));
        TORCH_CHECK(capture == cudaStreamCaptureStatusNone,
                    "allocate decode workspace before graph capture");
        cudaDeviceProp props;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&props, device_index));
        TORCH_CHECK(props.major == 10 && (props.minor == 0 || props.minor == 3),
                    "expected SM100 or SM103");
        TORCH_CHECK(num_experts > 0 && num_experts <= 65535 && top_k > 0 && top_k <= num_experts,
                    "invalid expert count or top_k");
        TORCH_CHECK(hidden > 0 && inter > 0 && hidden % 128 == 0 && inter % 128 == 0,
                    "hidden and intermediate must be positive multiples of 128");
        TORCH_CHECK(max_tokens >= 1 && max_tokens <= 512,
                    "invalid max_tokens capacity");
        const int64_t routes = int64_t(max_tokens) * top_k;
        TORCH_CHECK(routes <= 65535, "routes exceed 16-bit row_base capacity");
        auto group_bound = [e = int64_t(num_experts)](int64_t r, int n) {
            int64_t active = std::min(e, r);
            return active + (r - active) / n;
        };
        int tile8_max = num_experts > 128 ? std::min(max_tokens, 64) : std::min(max_tokens, 16);
        int tile16_max = num_experts <= 128 ? std::min(max_tokens, 64) : std::min(max_tokens, 32);
        int64_t v8 = group_bound(int64_t(tile8_max) * top_k, 8);
        int64_t v16 = group_bound(int64_t(tile16_max) * top_k, 16);
        int64_t v32 = max_tokens > tile16_max ? group_bound(routes, 32) : 0;
        max_v = static_cast<int>(std::max<int64_t>(1, std::max({v8, v16, v32})));
        int kwords_max = token_word_bucket(max_tokens);
        // Packed intermediate rows [routes + 32, inter] stay L2-resident (trailing guard rows cover last TMA box).
        int act_rows = static_cast<int>(routes) + 32;
        auto opt = at::TensorOptions().dtype(at::kByte).device(device);
        auto encode = tensor_map_encoder();
        state_ = at::empty({3 + max_v}, opt.dtype(at::kInt));
        vinfo_ = at::empty({max_v}, opt.dtype(at::kLong));
        token_bits_ = at::empty({int64_t(max_v) * kwords_max}, opt.dtype(at::kInt));
        expanded_ = at::empty({routes}, opt.dtype(at::kInt));
        act_ = at::empty({act_rows, inter}, opt);
        sf_ = at::zeros({max_v, inter / 128, 512}, opt);
        projected_ = at::empty({routes, hidden}, opt.dtype(at::kBFloat16));
        act8_ = tensor_map(encode, act_, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                            inter, act_rows, inter, 8, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        act16_ = tensor_map(encode, act_, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                            inter, act_rows, inter, 16, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        if (max_tokens > 32)
            act32_ = tensor_map(encode, act_, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                inter, act_rows, inter, 32, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        C10_CUDA_CHECK(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream()));
    }
};

class Plan {
    at::Tensor w1_, s1_, w2_, s2_;
    std::shared_ptr<Workspace> ws_;
    CUtensorMap map1_, map2_, act8_, act16_, act32_;
    Encoder encode_;
    Params params_{};
    int capacity_, sms_, num_experts_;
    int pdl_attrs_ = 0;

   public:
    Plan(at::Tensor w1, at::Tensor s1, at::Tensor w2, at::Tensor s2,
         int num_experts, int top_k, int start, int max_tokens,
         std::shared_ptr<Workspace> workspace = nullptr)
        : w1_(w1), s1_(s1), w2_(w2), s2_(s2), capacity_(max_tokens), num_experts_(num_experts) {
        TORCH_CHECK(w1.is_cuda() && w1.dim() == 3 && w2.dim() == 3,
                    "expected CUDA expert matrices [E, rows, packed K]");
        const auto device = w1.device();
        c10::cuda::CUDAGuard guard(device);
        cudaStreamCaptureStatus capture;
        C10_CUDA_CHECK(
            cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &capture));
        TORCH_CHECK(capture == cudaStreamCaptureStatusNone,
                    "prepare decode before graph capture");
        cudaDeviceProp props;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&props, w1.get_device()));
        TORCH_CHECK(props.major == 10 && (props.minor == 0 || props.minor == 3),
                    "expected SM100 or SM103");
        const int64_t local = w1.size(0), h = w2.size(1), i = w1.size(1) / 2;
        TORCH_CHECK(local > 0 && local <= 65535 && start >= 0 &&
                        local <= int64_t(num_experts) - start && top_k > 0 &&
                        top_k <= num_experts,
                    "invalid expert range or top_k");
        TORCH_CHECK(
            h > 0 && i > 0 && h % 128 == 0 && i % 128 == 0,
            "hidden and intermediate must be positive multiples of 128");
        constexpr auto limit = std::numeric_limits<int>::max();
        const int64_t routes = int64_t(max_tokens) * top_k;
        TORCH_CHECK(
            max_tokens >= 1 && max_tokens <= 512 && routes <= 65535 &&
                h <= limit / local && i <= limit / (2 * local) &&
                routes <= (limit - props.multiProcessorCount) /
                              std::max(i / 64, (h / 128 + 1) / 2),
            "invalid capacity or dimensions exceed task coordinates");
        TORCH_CHECK(route_table_bytes(token_word_bucket(max_tokens), local) <= kRouteSmem,
                    "expert bitmasks exceed the routing shared-memory capacity");
        check(w1, "g1_w", device, at::kByte, {local, 2 * i, h / 2}, 32);
        check(s1, "g1_s", device, at::kByte, {local, 2 * i * (h / 32)}, 16);
        check(w2, "g2_w", device, at::kByte, {local, h, i / 2}, 32);
        check(s2, "g2_s", device, at::kByte, {local, h * (i / 32)}, 16);
        encode_ = tensor_map_encoder();
        map1_ = tensor_map(encode_, w1, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
                           h, local * 2 * i, h / 2, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        map2_ = tensor_map(encode_, w2, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
                           i, local * h, i / 2, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        if (workspace) {
            TORCH_CHECK(workspace->device == device &&
                            workspace->hidden == h &&
                            workspace->inter == i &&
                            workspace->top_k == top_k &&
                            workspace->num_experts >= local &&
                            workspace->max_tokens >= max_tokens,
                        "shared decode workspace does not match plan geometry or capacity");
            ws_ = std::move(workspace);
        } else {
            ws_ = std::make_shared<Workspace>(
                w1.get_device(), num_experts, top_k,
                static_cast<int>(h), static_cast<int>(i), max_tokens);
        }
        act8_ = ws_->act8_;
        act16_ = ws_->act16_;
        act32_ = ws_->act32_;
        params_.group_count = ws_->state_.data_ptr<int>();
        params_.claim1 = params_.group_count + 1;
        params_.claim2 = params_.group_count + 2;
        params_.fc1_done = params_.group_count + 3;
        params_.capacity_v = ws_->max_v;
        params_.vinfo = reinterpret_cast<VInfo*>(ws_->vinfo_.data_ptr());
        params_.token_bits = reinterpret_cast<unsigned*>(ws_->token_bits_.data_ptr());
        params_.expanded_idx = ws_->expanded_.data_ptr<int>();
        params_.s1 = s1_.data_ptr<uint8_t>();
        params_.s2 = s2_.data_ptr<uint8_t>();
        params_.act = ws_->act_.data_ptr<uint8_t>();
        params_.act_sf = ws_->sf_.data_ptr<uint8_t>();
        params_.gemm2_out = reinterpret_cast<__nv_bfloat16*>(ws_->projected_.data_ptr());
        params_.inter = i;
        params_.hidden = h;
        params_.local = local;
        params_.top_k = top_k;
        params_.start = start;
        sms_ = props.multiProcessorCount;
        pdl_attrs_ = props.major >= 9 ? 1 : 0;
        configure<8, 2>(props, static_cast<int>(h), static_cast<int>(i));
        configure<16, 2>(props, static_cast<int>(h), static_cast<int>(i));
        if (local <= 1024) {
            cudaFuncAttributes attrs{};
            if (local <= 512) {
                C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, route_kernel<8, 1, kRouteMidThreads>));
                TORCH_CHECK(attrs.localSizeBytes == 0,
                            "mid-size routing requires a build with zero local-memory usage");
            }
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, route_kernel<8, 1, kRouteThreads>));
            TORCH_CHECK(attrs.localSizeBytes == 0,
                        "single-pass routing requires a build with zero local-memory usage");
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, route_kernel<16, 1, kRouteSmallThreads>));
            TORCH_CHECK(attrs.localSizeBytes == 0,
                        "small routing requires a build with zero local-memory usage");
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, route_kernel<16, 1, kRouteThreads>));
            TORCH_CHECK(attrs.localSizeBytes == 0,
                        "single-pass routing requires a build with zero local-memory usage");
        }
        if (local <= 128) {
            configure_warp_scan_route<8, 1>();
            configure_warp_scan_route<16, 1>();
            configure_warp_scan_route<16, 2>();
            if (capacity_ > 64) configure_warp_scan_route<32, 4>();
            if (capacity_ > 128) configure_warp_scan_route<32, 8>();
        } else {
            if (capacity_ > 32) configure<32, 2>(props, static_cast<int>(h), static_cast<int>(i));
        }
        if (capacity_ > 64) configure<32, 4>(props, static_cast<int>(h), static_cast<int>(i));
        if (capacity_ > 128) configure<32, 8>(props, static_cast<int>(h), static_cast<int>(i));
        if (capacity_ > 256) configure<32, 16>(props, static_cast<int>(h), static_cast<int>(i));
    }

    ~Plan() {
        if (ws_->route_owner == this) ws_->route_owner = nullptr;
        if (ws_->gemm_owner == this) ws_->gemm_owner = nullptr;
    }

    void run(const at::Tensor& x, const at::Tensor& sf, const at::Tensor& ids,
             const at::Tensor& scores, const at::Tensor& out) const {
        route(ids);
        run_routed(x, sf, ids, scores, out, nullptr, std::nullopt, 0.f);
    }

    void route(const at::Tensor& ids) const {
        const auto device = w1_.device();
        Params p = params_;
        TORCH_CHECK(ids.dim() == 2 && ids.size(0) > 0 && ids.size(0) <= capacity_,
                    "token count exceeds prepared capacity or is empty");
        const int tokens = ids.size(0);
        check(ids, "topk_ids", device, at::kInt, {tokens, p.top_k}, 4);
        c10::cuda::CUDAGuard guard(device);
        p.routes = tokens * p.top_k;
        p.ids = ids.data_ptr<int>();
        // A new route overwrites scratch needed by any pending finalization.
        ws_->gemm_owner = nullptr;
        ws_->route_owner = nullptr;
        dispatch_route(p, tokens);
        ws_->route_owner = this;
        ws_->route_ids = p.ids;
        ws_->route_tokens = tokens;
    }

    void gate_and_route(const at::Tensor& front_logits, const at::Tensor& bias,
                        float routed_scaling_factor,
                        const std::optional<at::Tensor>& num_valid_tokens,
                        const at::Tensor& topk_indices, const at::Tensor& topk_weights) const {
        const auto device = w1_.device();
        TORCH_CHECK(params_.top_k == 16 && num_experts_ >= 16 && num_experts_ <= 1024,
                    "gate_and_route requires top_k == 16 and 16 <= num_experts <= 1024");
        TORCH_CHECK(front_logits.device() == device &&
                        front_logits.scalar_type() == at::kBFloat16 &&
                        front_logits.dim() == 2 && front_logits.size(1) == num_experts_ &&
                        front_logits.stride(1) == 1 && front_logits.stride(0) >= num_experts_,
                    "front_logits requires BF16 [tokens, num_experts] with unit column stride ",
                    "and row_stride >= num_experts on the plan device");
        TORCH_CHECK(front_logits.size(0) > 0 && front_logits.size(0) <= capacity_,
                    "token count exceeds prepared capacity or is empty");
        const int tokens = front_logits.size(0);
        check(bias, "bias", device, at::kFloat, {num_experts_}, 4);
        check(topk_indices, "topk_indices", device, at::kInt, {tokens, 16}, 4);
        check(topk_weights, "topk_weights", device, at::kFloat, {tokens, 16}, 4);
        const int* valid = nullptr;
        if (num_valid_tokens.has_value()) {
            const auto& v = *num_valid_tokens;
            TORCH_CHECK(v.device() == device && v.scalar_type() == at::kInt &&
                            v.numel() == 1 && v.is_contiguous(),
                        "num_valid_tokens requires one contiguous int32 element on the plan device");
            valid = v.data_ptr<int>();
        }
        c10::cuda::CUDAGuard guard(device);
        Params p = params_;
        p.routes = tokens * p.top_k;
        p.ids = topk_indices.data_ptr<int>();
        GateRouteInputs gate{
            reinterpret_cast<const __nv_bfloat16*>(front_logits.data_ptr()),
            bias.data_ptr<float>(), valid, topk_indices.data_ptr<int>(),
            topk_weights.data_ptr<float>(), routed_scaling_factor, num_experts_,
            front_logits.stride(0)};
        ws_->gemm_owner = nullptr;
        ws_->route_owner = nullptr;
        if (use_tile8(tokens, p.local)) {
            launch_gate_route<8, 2>(p, gate);
        } else if (use_tile16(tokens, p.local)) {
            launch_gate_route<16, 2>(p, gate);
        } else if (tokens <= 64) launch_gate_route<32, 2>(p, gate);
        else if (tokens <= 128) launch_gate_route<32, 4>(p, gate);
        else if (tokens <= 256) launch_gate_route<32, 8>(p, gate);
        else launch_gate_route<32, 16>(p, gate);
        ws_->route_owner = this;
        ws_->route_ids = p.ids;
        ws_->route_tokens = tokens;
    }

    void run_routed(const at::Tensor& x, const at::Tensor& sf,
                    const at::Tensor& ids, const at::Tensor& scores,
                    const at::Tensor& out, const MoeNvlinkIpcWorkspace* ipc,
                    const std::optional<at::Tensor>& weight, float eps,
                    bool trigger_after_push = false) const {
        run_routed_gemm(x, sf, ids, scores);
        finalize_routed(ids, scores, out, ipc, weight, eps, trigger_after_push);
    }

    void run_routed_gemm(const at::Tensor& x, const at::Tensor& sf,
                         const at::Tensor& ids, const at::Tensor& scores,
                         int reserve_sms = 0) const {
        TORCH_CHECK(reserve_sms >= 0 && reserve_sms < sms_,
                    "reserve_sms must be nonnegative and smaller than the SM count");
        Params p = params_;
        const auto device = w1_.device();
        TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(0) <= capacity_,
                    "token count exceeds prepared capacity or is empty");
        const int tokens = x.size(0);
        check(x, "latent_q", device, at::kFloat8_e4m3fn, {tokens, p.hidden},
              16);
        TORCH_CHECK(sf.scalar_type() == at::kByte ||
                        sf.scalar_type() == at::kFloat8_e4m3fn,
                    "latent_sf must hold E8M0 bytes");
        check(sf, "latent_sf", device, sf.scalar_type(),
              {tokens, p.hidden / 32}, 4);
        check(ids, "topk_ids", device, at::kInt, {tokens, p.top_k}, 4);
        check(scores, "topk_weights", device, at::kFloat, {tokens, p.top_k}, 4);
        c10::cuda::CUDAGuard guard(device);
        auto xmap = tensor_map(encode_, x, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                               p.hidden, tokens, p.hidden, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        p.routes = tokens * p.top_k;
        p.xs = static_cast<const uint8_t*>(sf.data_ptr());
        p.ids = ids.data_ptr<int>();
        p.scores = scores.data_ptr<float>();
        TORCH_CHECK(ws_->route_owner == this && ws_->route_ids == p.ids &&
                    ws_->route_tokens == tokens,
                    "run_routed_gemm requires a matching route on this workspace");
        ws_->route_owner = nullptr;
        ws_->gemm_owner = this;
        ws_->gemm_ids = p.ids;
        ws_->gemm_scores = p.scores;
        ws_->gemm_tokens = tokens;
        if (use_tile8(tokens, p.local)) {
            launch_gemm<8, 2>(p, xmap, reserve_sms);
        } else if (use_tile16(tokens, p.local)) {
            launch_gemm<16, 2>(p, xmap, reserve_sms);
        } else if (tokens <= 64)
            launch_gemm<32, 2>(p, xmap, reserve_sms);
        else if (tokens <= 128)
            launch_gemm<32, 4>(p, xmap, reserve_sms);
        else if (tokens <= 256)
            launch_gemm<32, 8>(p, xmap, reserve_sms);
        else
            launch_gemm<32, 16>(p, xmap, reserve_sms);
    }

    void finalize_routed(const at::Tensor& ids, const at::Tensor& scores,
                         const at::Tensor& out, const MoeNvlinkIpcWorkspace* ipc,
                         const std::optional<at::Tensor>& weight, float eps,
                         bool trigger_after_push = false) const {
        Params p = params_;
        const auto device = w1_.device();
        TORCH_CHECK(ids.dim() == 2 && ids.size(0) > 0 && ids.size(0) <= capacity_,
                    "token count exceeds prepared capacity or is empty");
        const int tokens = ids.size(0);
        check(ids, "topk_ids", device, at::kInt, {tokens, p.top_k}, 4);
        check(scores, "topk_weights", device, at::kFloat, {tokens, p.top_k}, 4);
        p.routes = tokens * p.top_k;
        p.ids = ids.data_ptr<int>();
        p.scores = scores.data_ptr<float>();
        TORCH_CHECK(ws_->gemm_owner == this && ws_->gemm_ids == p.ids &&
                    ws_->gemm_scores == p.scores && ws_->gemm_tokens == tokens,
                    "finalize_routed requires a matching GEMM on this workspace");
        ws_->gemm_owner = nullptr;
        TORCH_CHECK(bool(ipc) == weight.has_value(), "IPC finalization requires a norm weight");
        if (ipc)
            ipc->check_finalize(device, tokens, p.hidden, *weight, out);
        else
            check(out, "out", device, at::kBFloat16, {tokens, p.hidden}, 16);
        c10::cuda::CUDAGuard guard(device);
        if (ipc)
            ipc->finalize(p, tokens, *weight, eps, out, trigger_after_push);
        else
            launch_finalize(p, tokens, static_cast<__nv_bfloat16*>(out.data_ptr()));
    }

   private:
    void dispatch_route(Params p, int tokens) const {
        if (p.local <= 128 && tokens <= 256) {
            if (use_tile8(tokens, p.local)) launch_route<8, 1, kRouteWarpScanThreads>(p);
            else if (tokens <= 32) launch_route<16, 1, kRouteWarpScanThreads>(p);
            else if (tokens <= 64) launch_route<16, 2, kRouteWarpScanThreads>(p);
            // Group size must match the GEMM tile and workspace capacity.
            else if (tokens <= 128) launch_route<32, 4, kRouteWarpScanThreads>(p);
            else launch_route<32, 8, kRouteWarpScanThreads>(p);
        } else if (use_tile8(tokens, p.local)) {
            if (tokens <= 32 && p.local <= 512) launch_route<8, 1, kRouteMidThreads>(p);
            else if (tokens <= 32 && p.local <= 1024) launch_route<8, 1, kRouteThreads>(p);
            else launch_route<8, 2>(p);
        } else if (tokens <= 32 && p.local <= 1024) {
            launch_route<16, 1, kRouteThreads>(p);
        } else if (use_tile16(tokens, p.local)) {
            launch_route<16, 2>(p);
        } else if (tokens <= 64)
            launch_route<32, 2>(p);
        else if (tokens <= 128)
            launch_route<32, 4>(p);
        else if (tokens <= 256)
            launch_route<32, 8>(p);
        else
            launch_route<32, 16>(p);
    }

    template <int N, int kWords>
    static void configure_warp_scan_route() {
        auto kernel = route_kernel<N, kWords, kRouteWarpScanThreads>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kRouteSmem));
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
        TORCH_CHECK(attrs.localSizeBytes == 0,
                    "warp-scan routing requires a build with zero local-memory usage");
    }

    template <int N, int kWords>
    void configure(const cudaDeviceProp& props, int h, int i) {
        TORCH_CHECK(props.sharedMemPerBlockOptin >= kSmem,
                    "insufficient opt-in shared memory for MXFP4 decode");
        C10_CUDA_CHECK(cudaFuncSetAttribute(route_kernel<N, kWords>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kRouteSmem));
        cudaFuncAttributes route_attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&route_attrs, route_kernel<N, kWords>));
        TORCH_CHECK(route_attrs.localSizeBytes == 0,
                    "routing requires a build with zero local-memory usage");
        if (params_.top_k == 16 && num_experts_ <= 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(gate_route_kernel<N, kWords>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kRouteSmem));
            cudaFuncAttributes attrs{};
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, gate_route_kernel<N, kWords>));
            TORCH_CHECK(attrs.localSizeBytes == 0,
                        "gate_and_route requires a build with zero local-memory usage");
        }
        auto kernel = h == 3584 && i == 384 ? moe_kernel<N, kWords, 3584, 384>
                                          : moe_kernel<N, kWords, 0, 0>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
        TORCH_CHECK(attrs.localSizeBytes == 0,
                    "routed GEMM requires a build with zero local-memory usage");
    }

    template <int N, int kWords, int kThreads = kRouteThreads>
    void launch_route(Params p) const {
        if constexpr (kThreads == kRouteWarpScanThreads)
            TORCH_CHECK(p.local <= 128 && p.routes / p.top_k <= 256,
                        "warp-scan routing requires <=128 experts and <=256 tokens");
        if constexpr (kWords == 1)
            TORCH_CHECK(p.local <= 1024 && p.routes / p.top_k <= 32,
                        "single-word routing requires <=1024 experts and <=32 tokens");
        cudaLaunchConfig_t cfg{};
        cfg.stream = c10::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = pdl_attrs_;
        cfg.gridDim = 2;
        cfg.blockDim = kThreads;
        cfg.dynamicSmemBytes = kWords == 1 ? 0 : route_table_bytes(kWords, p.local);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, route_kernel<N, kWords, kThreads>, p));
    }

    template <int N, int kWords>
    void launch_gate_route(Params p, GateRouteInputs gate) const {
        cudaLaunchConfig_t cfg{};
        cfg.stream = c10::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = pdl_attrs_;
        cfg.gridDim = 2;
        cfg.blockDim = kRouteThreads;
        cfg.dynamicSmemBytes = route_table_bytes(kWords, p.local) +
            p.routes * sizeof(uint16_t);
        TORCH_CHECK(cfg.dynamicSmemBytes <= kRouteSmem,
                    "gate_and_route exceeds the routing shared-memory capacity");
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gate_route_kernel<N, kWords>, p, gate));
    }

    template <int N, int kWords>
    void launch_gemm(Params p, const CUtensorMap& xmap, int reserve_sms) const {
        cudaLaunchConfig_t cfg{};
        cfg.stream = c10::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cfg.gridDim = sms_ - reserve_sms;
        cfg.blockDim = kThreads;
        cfg.dynamicSmemBytes = sizeof(Pipeline<N>);
        const CUtensorMap& act_main = (N == 8) ? act8_ : ((N == 16) ? act16_ : act32_);
        if (p.hidden == 3584 && p.inter == 384) {
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_kernel<N, kWords, 3584, 384>,
                                              map1_, map2_, xmap,
                                              act_main, act16_, act8_, p));
        } else {
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_kernel<N, kWords, 0, 0>,
                                              map1_, map2_, xmap,
                                              act_main, act16_, act8_, p));
        }
    }

    void launch_finalize(Params p, int tokens, __nv_bfloat16* out) const {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cfg.stream = c10::cuda::getCurrentCUDAStream();
        constexpr int kFinThreads = 128;
        cfg.blockDim = kFinThreads;
        cfg.gridDim = dim3((p.hidden / 8 - 1) / kFinThreads + 1, tokens);
        if (p.top_k == 16) {
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, finalize_kernel<16>, p, out));
        } else {
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, finalize_kernel<0>, p, out));
        }
    }
};

}  // namespace
}  // namespace mxfp4_decode

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using mxfp4_decode::MoeNvlinkIpcWorkspace;
    pybind11::class_<MoeNvlinkIpcWorkspace>(m, "MoeNvlinkIpcWorkspace")
        .def(pybind11::init<std::vector<at::Tensor>, int, int, int, unsigned long long>())
        .def(pybind11::init<at::Tensor, uintptr_t, int, int, int, unsigned long long, std::vector<uintptr_t>>(),
             pybind11::arg("buffer"), pybind11::arg("mc_ptr"), pybind11::arg("rank"),
             pybind11::arg("capacity"), pybind11::arg("hidden"), pybind11::arg("timeout_ns"),
             pybind11::arg("peer_ptrs") = std::vector<uintptr_t>{})
        .def_static("multicast_bytes", &MoeNvlinkIpcWorkspace::multicast_bytes)
        .def("nvls_allreduce_bf16", &MoeNvlinkIpcWorkspace::all_reduce,
             pybind11::arg("x"), pybind11::arg("out"), pybind11::arg("max_ctas") = 0,
             pybind11::arg("signal_shared_done") = false)
        .def("up_pull_buffer", &MoeNvlinkIpcWorkspace::up_pull_buffer)
        .def("allgather_add_pull_bf16", &MoeNvlinkIpcWorkspace::allgather_add_pull_bf16)
        .def("allgather_add_bf16", &MoeNvlinkIpcWorkspace::allgather_add,
             pybind11::arg("local_slice"), pybind11::arg("addend"), pybind11::arg("out"),
             pybind11::arg("wait_shared_done") = false)
        .def("up_proj_allgather_add_bf16", &MoeNvlinkIpcWorkspace::up_proj_allgather_add_bf16)
        .def("up_proj_gemv_push_bf16", &MoeNvlinkIpcWorkspace::up_proj_gemv_push)
        .def("allgather_add_bf16_recv", &MoeNvlinkIpcWorkspace::allgather_add_recv)
        .def("up_proj_gemv_allgather_add_bf16", &MoeNvlinkIpcWorkspace::up_proj_gemv_allgather_add_bf16)
        .def("ar_attn_res_rmsnorm", &MoeNvlinkIpcWorkspace::ar_attn_res_rmsnorm,
             pybind11::arg("partial"), pybind11::arg("prefix"), pybind11::arg("block_residual"),
             pybind11::arg("cw"), pybind11::arg("norm_weight"), pybind11::arg("res_eps"),
             pybind11::arg("norm_eps"), pybind11::arg("norm_out"),
             pybind11::arg("prefix_out") = std::nullopt, pybind11::arg("write_prefix_out") = true)
        .def("allgather_add_attn_res_rmsnorm", &MoeNvlinkIpcWorkspace::allgather_add_attn_res_rmsnorm,
             pybind11::arg("local_slice"), pybind11::arg("addend"), pybind11::arg("prefix"),
             pybind11::arg("block_residual"), pybind11::arg("cw"), pybind11::arg("norm_weight"),
             pybind11::arg("res_eps"), pybind11::arg("norm_eps"), pybind11::arg("norm_out"),
             pybind11::arg("prefix_out") = std::nullopt, pybind11::arg("write_prefix_out") = true)
        .def("moe_finalize_ar_rmsnorm", &MoeNvlinkIpcWorkspace::finalize_packed,
             pybind11::arg("projected"), pybind11::arg("scores"), pybind11::arg("weight"),
             pybind11::arg("eps"), pybind11::arg("out"), pybind11::arg("trigger_after_push") = false)
        .def_static("storage_bytes", &MoeNvlinkIpcWorkspace::bytes)
        .def("front_mxfp8_quant_allgather", &MoeNvlinkIpcWorkspace::front);
    using mxfp4_decode::Plan;
    using mxfp4_decode::Workspace;
    pybind11::class_<Workspace, std::shared_ptr<Workspace>>(m, "Workspace")
        .def(pybind11::init<int, int, int, int, int, int>())
        .def_readonly("state", &Workspace::state_)
        .def_readonly("vinfo", &Workspace::vinfo_)
        .def_readonly("token_bits", &Workspace::token_bits_)
        .def_readonly("expanded_idx", &Workspace::expanded_);
    pybind11::class_<Plan>(m, "Plan")
        .def(pybind11::init<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int,
                            int, int, int, std::shared_ptr<Workspace>>(),
             pybind11::arg("w1"), pybind11::arg("s1"), pybind11::arg("w2"),
             pybind11::arg("s2"), pybind11::arg("num_experts"),
             pybind11::arg("top_k"), pybind11::arg("start"),
             pybind11::arg("max_tokens"),
             pybind11::arg("workspace") = nullptr)
        .def("run", &Plan::run)
        .def("route", &Plan::route)
        .def("gate_and_route", &Plan::gate_and_route, pybind11::arg("front_logits"),
             pybind11::arg("bias"), pybind11::arg("routed_scaling_factor"),
             pybind11::arg("num_valid_tokens"), pybind11::arg("topk_indices"),
             pybind11::arg("topk_weights"))
        .def("run_routed_gemm", &Plan::run_routed_gemm, pybind11::arg("x"),
             pybind11::arg("sf"), pybind11::arg("ids"), pybind11::arg("scores"),
             pybind11::arg("reserve_sms") = 0)
        .def("finalize_routed", &Plan::finalize_routed, pybind11::arg("ids"),
             pybind11::arg("scores"), pybind11::arg("out"),
             pybind11::arg("ipc") = nullptr, pybind11::arg("weight") = std::nullopt,
             pybind11::arg("eps") = 1e-6f, pybind11::arg("trigger_after_push") = false)
        .def("run_routed", &Plan::run_routed, pybind11::arg("x"), pybind11::arg("sf"),
             pybind11::arg("ids"), pybind11::arg("scores"), pybind11::arg("out"),
             pybind11::arg("ipc") = nullptr, pybind11::arg("weight") = std::nullopt,
             pybind11::arg("eps") = 1e-6f, pybind11::arg("trigger_after_push") = false);
}
