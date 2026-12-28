// Eight-rank peer pulls and block attention residuals on one ordered stream.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <memory>
#include <vector>

namespace cg = cooperative_groups;
namespace {
constexpr int peers = 8;
using Tag = unsigned long long;
struct alignas(128) Signals {
    Tag ready, reduced, done;
};
struct Mappings {
    Signals* ptr[peers];
    int rank;
    int64_t slot_vectors;
    __device__ uint4* input(int peer, Tag step) const {
        return reinterpret_cast<uint4*>(ptr[peer] + 1) + ((step - 1) & 1) * slot_vectors;
    }
    __device__ uint4* slice(int peer, Tag step) const {
        return reinterpret_cast<uint4*>(ptr[peer] + 1) + 2 * slot_vectors
               + ((step - 1) & 1) * (slot_vectors / peers);
    }
};
struct Operands {
    const uint4 *partial, *prefix, *bank, *weight;
    const float* cw;
    uint4 *norm_out, *prefix_out;
    int tokens, width;  // width in uint4 vectors
    float res_eps;
};

__device__ Tag acquire(const Tag* p) {
    Tag value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(p) : "memory");
    return value;
}

template <Tag Signals::*phase>
__device__ void rendezvous(const Mappings& m, Tag step) {
    auto grid = cg::this_grid();
    grid.sync();
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            __threadfence_system();
            asm volatile("st.release.sys.global.u64 [%0], %1;" ::
                         "l"(&(m.ptr[m.rank]->*phase)), "l"(step) : "memory");
        }
        if (threadIdx.x < peers) {
            // A faster peer may already have advanced. Compare modulo 2^64.
            while (static_cast<long long>(acquire(&(m.ptr[threadIdx.x]->*phase)) - step) < 0) {}
        }
    }
    grid.sync();
}

__device__ __forceinline__ void unpack(uint4 v, float (&values)[8]) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 a = __bfloat1622float2(pairs[i]);
        values[2*i] = a.x;
        values[2*i+1] = a.y;
    }
}
__device__ __forceinline__ uint4 pack(const float (&values)[8]) {
    uint4 v;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        pairs[i] = __float22bfloat162_rn(make_float2(values[2*i], values[2*i+1]));
    return v;
}
__device__ uint4 pull_sum(const Mappings& m, Tag step, int64_t vec) {
    float sum[8] = {};
    #pragma unroll
    for (int r = 0; r < peers; ++r) {
        float x[8];
        unpack(m.input(r, step)[vec], x);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += x[i];
    }
    return pack(sum);
}

__device__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

template<int NB>
__global__ void __launch_bounds__(512) attn_res_allreduce_rmsnorm_nvlink(Mappings m, Operands a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto grid = cg::this_grid();
    auto cluster = cg::this_cluster();
    const int rank_in_cluster = cluster.block_rank();
    const int tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const int column = rank_in_cluster * blockDim.x + tid;
    const int64_t thread = grid.thread_rank(), stride = grid.size();
    const int64_t count = static_cast<int64_t>(a.tokens) * a.width;
    const Tag step = acquire(&m.ptr[m.rank]->done) + 1;
    uint4* input = m.input(m.rank, step);
    if (input != a.partial) {
        for (int64_t i = thread; i < count; i += stride) input[i] = a.partial[i];
    }
    rendezvous<&Signals::ready>(m, step);

    const int slice_width = a.width / peers;
    const bool two_shot = a.tokens > 64;
    if (two_shot) {
        uint4* slice = m.slice(m.rank, step);
        for (int64_t i = thread; i < count / peers; i += stride) {
            int64_t src = (i / slice_width) * a.width + m.rank * slice_width + i % slice_width;
            slice[i] = pull_sum(m, step, src);
        }
        rendezvous<&Signals::reduced>(m, step);
    }

    __shared__ float sq[16][NB+1], dot[16][NB+1];
    __shared__ float block_sq[NB+1], block_dot[NB+1];
    __shared__ float norm_sq[16], block_norm;
    const int clusters = gridDim.x / cluster.num_blocks();
    const float inv_h = 1.f / (a.width * 8);
    float cw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) cw[j] = a.cw[column * 8 + j];
    for (int64_t token = blockIdx.x / cluster.num_blocks(); token < a.tokens; token += clusters) {
        const int64_t vec = token * a.width + column;
        uint4 rows[NB+1];
        uint4 prefix = two_shot
            ? m.slice(column / slice_width, step)[token * slice_width + column % slice_width]
            : pull_sum(m, step, vec);
        if (a.prefix) {
            float x[8], p[8];
            unpack(prefix, x);
            unpack(a.prefix[vec], p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) x[i] += p[i];
            prefix = pack(x);
        }
        if (a.prefix_out) a.prefix_out[vec] = prefix;
        rows[NB] = prefix;
        #pragma unroll
        for (int r = 0; r < NB; ++r)
            rows[r] = a.bank[(token * NB + r) * a.width + column];

        #pragma unroll
        for (int r = 0; r <= NB; ++r) {
            float x[8], s = 0.f, d = 0.f;
            unpack(rows[r], x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s = fmaf(x[i], x[i], s);
                d = fmaf(x[i], cw[i], d);
            }
            s = warp_sum(s);
            d = warp_sum(d);
            if (lane == 0) { sq[warp][r] = s; dot[warp][r] = d; }
        }
        __syncthreads();
        if (tid <= NB) {
            float s = 0.f, d = 0.f;
            for (int w = 0; w < blockDim.x / 32; ++w) {
                s += sq[w][tid];
                d += dot[w][tid];
            }
            block_sq[tid] = s;
            block_dot[tid] = d;
        }
        cluster.sync();
        float score = -FLT_MAX;
        if (lane <= NB) {
            float s = 0.f, d = 0.f;
            for (int c = 0; c < cluster.num_blocks(); ++c) {
                s += *cluster.map_shared_rank(&block_sq[lane], c);
                d += *cluster.map_shared_rank(&block_dot[lane], c);
            }
            float rrms = rsqrtf(s * inv_h + a.res_eps);
            score = rrms == 0.f ? 0.f : d * rrms;
        }
        float maximum = score;
        #pragma unroll
        for (int d = 8; d; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        float prob = lane <= NB ? expf(score - maximum) : 0.f;
        prob /= warp_sum(prob);
        float mixed[8] = {};
        #pragma unroll
        for (int k = 0; k <= NB; ++k) {
            int r = k == 0 ? NB : k - 1;  // Match the prefix-first CUDA depth mix.
            float p = __shfl_sync(0xffffffff, prob, r);
            float x[8];
            unpack(rows[r], x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mixed[i] = fmaf(p, x[i], mixed[i]);
        }
        unpack(pack(mixed), mixed);
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(mixed[i], mixed[i], s);
        s = warp_sum(s);
        if (lane == 0) norm_sq[warp] = s;
        __syncthreads();
        if (tid == 0) {
            float total = 0.f;
            for (int w = 0; w < blockDim.x / 32; ++w) total += norm_sq[w];
            block_norm = total;
        }
        cluster.sync();
        float total = 0.f, weight[8];
        for (int c = 0; c < cluster.num_blocks(); ++c)
            total += *cluster.map_shared_rank(&block_norm, c);
        float inv = rsqrtf(total * inv_h + 1e-5f);
        unpack(a.weight[column], weight);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mixed[i] = mixed[i] * inv * weight[i];
        a.norm_out[vec] = pack(mixed);
        cluster.sync();  // All DSM readers must finish before shared storage is reused.
    }
    // Includes the final remote reads. Either input slot may be handed to an
    // upstream producer on the same stream immediately after this kernel.
    rendezvous<&Signals::done>(m, step);
#else
    asm volatile("trap;");
#endif
}

using Kernel = void (*)(Mappings, Operands);
constexpr Kernel kernels[] = {
    attn_res_allreduce_rmsnorm_nvlink<1>, attn_res_allreduce_rmsnorm_nvlink<2>,
    attn_res_allreduce_rmsnorm_nvlink<3>, attn_res_allreduce_rmsnorm_nvlink<4>,
    attn_res_allreduce_rmsnorm_nvlink<5>, attn_res_allreduce_rmsnorm_nvlink<6>,
    attn_res_allreduce_rmsnorm_nvlink<7>, attn_res_allreduce_rmsnorm_nvlink<8>
};

struct Launch {
    cudaLaunchAttribute attrs[2]{};
    cudaLaunchConfig_t cfg{};
    Launch(int clusters, int size, int threads, cudaStream_t stream) {
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {static_cast<unsigned>(size), 1, 1};
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        cfg.gridDim = dim3(clusters * size);
        cfg.blockDim = dim3(threads);
        cfg.stream = stream;
    }
};

class Workspace {
    int device, capacity, hidden;
    Mappings m{};
    int resident[2][8]{};
    at::Tensor inputs;
    bool connected = false;
public:
    Workspace(int dev, int rank, int tokens, int h)
        : device(dev), capacity(tokens), hidden(h) {
        TORCH_CHECK(rank >= 0 && rank < peers && tokens > 0, "invalid rank or capacity");
        TORCH_CHECK(h >= 512 && h <= 8192 && h % 512 == 0, "invalid hidden size");
        c10::cuda::CUDAGuard guard(device);
        int cc;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev));
        TORCH_CHECK(cc >= 9, "thread block clusters require compute capability >= 9");
        // A bounded, cooperative grid prevents inter-rank waits from starving
        // unscheduled blocks. Query occupancy only at workspace creation.
        for (int size : {2, 4}) {
            int threads = h / (8 * size);
            if (threads % 32 != 0) continue;
            for (int nb = 0; nb < 8; ++nb) {
                Launch launch(65536, size, threads, nullptr);
                int& limit = resident[size / 2 - 1][nb];
                C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&limit, kernels[nb], &launch.cfg));
                TORCH_CHECK(limit > 0, "no resident CUDA clusters for this layout");
            }
        }
        m.rank = rank;
        m.slot_vectors = static_cast<int64_t>(tokens) * h / 8;
        const size_t bytes = sizeof(Signals) + sizeof(uint4) * (2 * m.slot_vectors
                                                                + 2 * (m.slot_vectors / peers));
        Signals* local = nullptr;
        C10_CUDA_CHECK(cudaMalloc(&local, bytes));
        // The exporter lives as long as any public input-slot view.
        auto owner = std::shared_ptr<Signals>(local, [dev](Signals* p) {
            c10::cuda::CUDAGuard guard(dev);
            C10_CUDA_CHECK_WARN(cudaFree(p));
        });
        C10_CUDA_CHECK(cudaMemset(local, 0, sizeof(Signals)));
        C10_CUDA_CHECK(cudaDeviceSynchronize());  // Before distributing the handle.
        inputs = torch::from_blob(local + 1, {2, tokens, h}, [owner](void*) {},
                                  torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kBFloat16));
        m.ptr[rank] = local;
    }
    py::bytes handle() const {
        c10::cuda::CUDAGuard guard(device);
        cudaIpcMemHandle_t h;
        C10_CUDA_CHECK(cudaIpcGetMemHandle(&h, m.ptr[m.rank]));
        return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    void connect(const std::vector<std::string>& handles) {
        TORCH_CHECK(!connected && handles.size() == peers, "expected eight IPC handles");
        c10::cuda::CUDAGuard guard(device);
        for (int r = 0; r < peers; ++r) {
            if (r == m.rank) continue;
            TORCH_CHECK(!m.ptr[r] && handles[r].size() == sizeof(cudaIpcMemHandle_t),
                        "invalid or previously opened IPC handle");
            cudaIpcMemHandle_t h;
            std::memcpy(&h, handles[r].data(), sizeof(h));
            void* ptr = nullptr;
            C10_CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
            m.ptr[r] = static_cast<Signals*>(ptr);
        }
        connected = true;
    }
    void disconnect() {
        c10::cuda::CUDAGuard guard(device);
        connected = false;
        for (int r = 0; r < peers; ++r) {
            if (r != m.rank && m.ptr[r]) {
                C10_CUDA_CHECK(cudaIpcCloseMemHandle(m.ptr[r]));
                m.ptr[r] = nullptr;
            }
        }
    }
    ~Workspace() {
        c10::cuda::CUDAGuard guard(device);
        for (int r = 0; r < peers; ++r)
            if (r != m.rank && m.ptr[r]) C10_CUDA_CHECK_WARN(cudaIpcCloseMemHandle(m.ptr[r]));
    }
    at::Tensor slots() const { return inputs; }

    void run(at::Tensor partial, c10::optional<at::Tensor> prefix, at::Tensor bank,
             at::Tensor cw, at::Tensor weight, at::Tensor out,
             c10::optional<at::Tensor> prefix_out, double res_eps) {
        TORCH_CHECK(connected, "IPC workspace has no peer mappings");
        c10::cuda::CUDAGuard guard(device);
        auto check = [&](const at::Tensor& t, at::IntArrayRef shape, at::ScalarType type) {
            TORCH_CHECK(t.device() == inputs.device() && t.scalar_type() == type &&
                        t.sizes() == shape && t.is_contiguous() &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                        "invalid fused AttnRes tensor shape, dtype, alignment or device");
        };
        TORCH_CHECK(partial.dim() == 2 && bank.dim() == 3, "invalid partial or bank rank");
        const int64_t b = partial.size(0), nb = bank.size(1);
        TORCH_CHECK(b > 0 && b <= capacity && nb >= 1 && nb <= 8, "invalid B or NB");
        check(partial, {b, hidden}, at::kBFloat16);
        check(bank, {b, nb, hidden}, at::kBFloat16);
        check(cw, {hidden}, at::kFloat);
        check(weight, {hidden}, at::kBFloat16);
        check(out, {b, hidden}, at::kBFloat16);
        if (prefix) check(*prefix, {b, hidden}, at::kBFloat16);
        if (prefix_out) check(*prefix_out, {b, hidden}, at::kBFloat16);
        auto vec = [](const at::Tensor& t) { return static_cast<uint4*>(t.data_ptr()); };
        Operands a{vec(partial), prefix ? vec(*prefix) : nullptr, vec(bank), vec(weight),
                   cw.data_ptr<float>(), vec(out), prefix_out ? vec(*prefix_out) : nullptr,
                   static_cast<int>(b), hidden / 8, static_cast<float>(res_eps)};
        const int size = b <= 16 && hidden % 1024 == 0 ? 4 : 2;
        const int clusters = std::min<int>(b, resident[size / 2 - 1][nb - 1]);
        Launch launch(clusters, size, hidden / (8 * size), c10::cuda::getCurrentCUDAStream(device));
        C10_CUDA_CHECK(cudaLaunchKernelEx(&launch.cfg, kernels[nb - 1], m, a));
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    py::class_<Workspace>(module, "Workspace")
        .def(py::init<int, int, int, int>())
        .def("handle", &Workspace::handle)
        .def("connect", &Workspace::connect)
        .def("disconnect", &Workspace::disconnect)
        .def("input_slots", &Workspace::slots)
        .def("attn_res_allreduce_rmsnorm_nvlink", &Workspace::run);
}
