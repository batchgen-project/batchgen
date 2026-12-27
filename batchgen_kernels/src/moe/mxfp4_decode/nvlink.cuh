// Eight-rank MoE NVLink collectives. Unicast uses two slots and per-CTA
// peer flags. NVSwitch multicast alternates two buffers per collective.
#pragma once
#include "pdl.cuh"
#include "persistent.cuh"
#include "../routing/mxfp8_scale.cuh"
#include <algorithm>
#include <cstdio>
#include <cub/block/block_reduce.cuh>

namespace mxfp4_decode {
namespace {
constexpr int kPeers = 8;
constexpr int kPeerThreads = 256;
constexpr int kFront448Threads = 14 * 32;
constexpr int kAgThreads = 128;
constexpr int kAgWideThreads = 512;
constexpr int kAgRecvThreads = 64;
constexpr int kGridCap = 128;
constexpr int kOneShotMaxTokens = 32;
constexpr int kMaxRowsPerCta = (512 + kGridCap - 1) / kGridCap;  // 4
using Epoch = unsigned long long;
constexpr int kMaxAgCols = 1024;

struct PhaseCounter {
    uint32_t phase, arrived;
};

// Each sender contributes one slice; each receiver holds all eight slices.
// Each generation refills its packets before the slot is reused.
struct GatherWorkspace {
    uint8_t* peers[kPeers]{};
    uint8_t* mc;
    int rank, capacity;
    Epoch timeout_ns;

    __host__ __device__ static size_t data_offset(int) {
        return 128;
    }
    static size_t bytes(int capacity) {
        return data_offset(capacity) + size_t(2) * capacity * kPeers * kMaxAgCols * sizeof(__nv_bfloat16);
    }
    __device__ PhaseCounter& counter() const {
        return *reinterpret_cast<PhaseCounter*>(peers[rank]);
    }
    __device__ uint4* slice(uint8_t* base, int slot, int row, int src) const {
        return reinterpret_cast<uint4*>(base + data_offset(capacity)) +
            ((size_t(slot) * capacity + row) * kPeers + src) * (kMaxAgCols / 8);
    }
    __device__ uint4* dense_slice(uint8_t* base, int slot, int src, int rows, int vecs) const {
        return reinterpret_cast<uint4*>(base + data_offset(capacity)) +
            size_t(slot) * capacity * kPeers * (kMaxAgCols / 8) + size_t(src) * rows * vecs;
    }
};

struct alignas(128) CtaPeerFlags {
    Epoch peer[kPeers];
};

__device__ __forceinline__ size_t align16(size_t n) {
    return (n + 15) & ~size_t(15);
}

__device__ __forceinline__ size_t align128(size_t n) {
    return (n + 127) & ~size_t(127);
}

__host__ __device__ __forceinline__ size_t front_peer_stride(int hidden) {
    const size_t cols = static_cast<size_t>(hidden / kPeers);
    const size_t blocks = cols / 32;
    return ((cols + blocks) + 15) & ~size_t(15);
}

struct PeerWorkspace {
    uint8_t* base[kPeers];
    int rank;
    int hidden;
    int capacity;
    int grid_cap;
    Epoch timeout_ns;
    // Byte offsets inside each peer's contiguous IPC allocation.
    size_t off_front_flags;   // [2][grid_cap] CtaPeerFlags
    size_t off_front_epoch;   // [grid_cap] Epoch (local-only)
    size_t off_front_data;    // [2][capacity][kPeers][front_peer_stride]
    size_t off_fin_flags;     // [2][grid_cap] CtaPeerFlags
    size_t off_fin_ss_flags;  // [2][grid_cap] CtaPeerFlags
    size_t off_fin_epoch;     // [grid_cap] Epoch (local-only)
    size_t off_fin_ss_data;   // [2][capacity][kPeers] float
    size_t off_fin_1shot;     // [2][min(cap,32)][kPeers][hidden * 2]
    size_t off_fin_full_flags;
    size_t off_fin_full;
    size_t off_ag;
    size_t off_fin_rs;        // [2][capacity][kPeers][(hidden / kPeers) * 2]

    __device__ __forceinline__ Epoch* front_flag(int peer, int slot, int cta, int src) const {
        auto* arr = reinterpret_cast<CtaPeerFlags*>(base[peer] + off_front_flags);
        return &arr[slot * grid_cap + cta].peer[src];
    }
    __device__ __forceinline__ Epoch* local_front_epoch(int cta) const {
        return reinterpret_cast<Epoch*>(base[rank] + off_front_epoch) + cta;
    }
    __device__ __forceinline__ uint8_t* front_slot(int peer, int slot, int row, int src) const {
        const size_t stride = front_peer_stride(hidden);
        return base[peer] + off_front_data
            + ((size_t(slot) * capacity + row) * kPeers + src) * stride;
    }

    __device__ __forceinline__ Epoch* fin_flag(int peer, int slot, int cta, int src) const {
        auto* arr = reinterpret_cast<CtaPeerFlags*>(base[peer] + off_fin_flags);
        return &arr[slot * grid_cap + cta].peer[src];
    }
    __device__ __forceinline__ Epoch* fin_ss_flag(int peer, int slot, int cta, int src) const {
        auto* arr = reinterpret_cast<CtaPeerFlags*>(base[peer] + off_fin_ss_flags);
        return &arr[slot * grid_cap + cta].peer[src];
    }
    __device__ __forceinline__ Epoch* local_fin_epoch(int cta) const {
        return reinterpret_cast<Epoch*>(base[rank] + off_fin_epoch) + cta;
    }
    __device__ __forceinline__ float* fin_ss_slot(int peer, int slot, int row, int src) const {
        return reinterpret_cast<float*>(base[peer] + off_fin_ss_data)
            + (size_t(slot) * capacity + row) * kPeers + src;
    }
    __device__ __forceinline__ uint4* fin_1shot_slot(int peer, int slot, int row, int src) const {
        const int cap1 = capacity < kOneShotMaxTokens ? capacity : kOneShotMaxTokens;
        const size_t row_bytes = size_t(hidden) * sizeof(__nv_bfloat16);
        return reinterpret_cast<uint4*>(
            base[peer] + off_fin_1shot
            + ((size_t(slot) * cap1 + row) * kPeers + src) * row_bytes);
    }
    __device__ Epoch* fin_full_flag(int peer, int slot, int cta, int src) const {
        auto* flags = reinterpret_cast<CtaPeerFlags*>(base[peer] + off_fin_full_flags);
        return &flags[slot * grid_cap + cta].peer[src];
    }
    __device__ uint4* fin_full_slot(int peer, int slot, int row) const {
        return reinterpret_cast<uint4*>(base[peer] + off_fin_full)
            + (size_t(slot) * capacity + row) * (hidden / 8);
    }
    __device__ __forceinline__ uint4* fin_rs_slot(int peer, int slot, int row, int src) const {
        const size_t slice_bytes = size_t(hidden / kPeers) * sizeof(__nv_bfloat16);
        return reinterpret_cast<uint4*>(
            base[peer] + off_fin_rs
            + ((size_t(slot) * capacity + row) * kPeers + src) * slice_bytes);
    }
};

__host__ inline size_t layout_peer_workspace(PeerWorkspace& ws, int capacity, int hidden, int grid_cap) {
    auto bump = [](size_t cur, size_t n) -> size_t { return ((cur + n) + 127) & ~size_t(127); };
    size_t off = 0;
    ws.off_front_flags = off;
    off = bump(off, size_t(2) * grid_cap * sizeof(CtaPeerFlags));
    ws.off_front_epoch = off;
    off = bump(off, size_t(grid_cap) * sizeof(Epoch));
    ws.off_front_data = off;
    off = bump(off, size_t(2) * capacity * kPeers * front_peer_stride(hidden));

    ws.off_fin_flags = off;
    off = bump(off, size_t(2) * grid_cap * sizeof(CtaPeerFlags));
    ws.off_fin_ss_flags = off;
    off = bump(off, size_t(2) * grid_cap * sizeof(CtaPeerFlags));
    ws.off_fin_epoch = off;
    off = bump(off, size_t(grid_cap) * sizeof(Epoch));
    ws.off_fin_ss_data = off;
    off = bump(off, size_t(2) * capacity * kPeers * sizeof(float));
    ws.off_fin_1shot = off;
    const int cap1 = capacity < kOneShotMaxTokens ? capacity : kOneShotMaxTokens;
    off = bump(off, size_t(2) * cap1 * kPeers * size_t(hidden) * sizeof(__nv_bfloat16));
    ws.off_fin_rs = off;
    off = bump(off, size_t(2) * capacity * kPeers * size_t(hidden / kPeers) * sizeof(__nv_bfloat16));
    ws.off_fin_full_flags = off;
    off = bump(off, size_t(2) * grid_cap * sizeof(CtaPeerFlags));
    ws.off_fin_full = off;
    off = bump(off, size_t(2) * capacity * hidden * sizeof(__nv_bfloat16));
    ws.off_ag = off;
    off = bump(off, GatherWorkspace::bytes(capacity));
    return off;
}

__device__ __forceinline__ void st_sys_u4(uint4* dst, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_sys_u4(const uint4* src) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    return v;
}

__device__ __forceinline__ uint8_t packet_byte(uint4 v, int index) {
    const unsigned word = index < 4 ? v.x : index < 8 ? v.y : index < 12 ? v.z : v.w;
    return static_cast<uint8_t>(word >> ((index & 3) * 8));
}

__device__ __forceinline__ void st_sys_f32(float* dst, float v) {
    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
}

__device__ __forceinline__ float ld_sys_f32(const float* src) {
    float v;
    asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(src) : "memory");
    return v;
}

__device__ __forceinline__ Epoch acquire_epoch(const Epoch* address) {
    Epoch epoch;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(epoch) : "l"(address) : "memory");
    return epoch;
}

__device__ __forceinline__ void release_epoch(Epoch* address, Epoch epoch) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(address), "l"(epoch) : "memory");
}

__device__ __forceinline__ Epoch timer_ns() {
    Epoch now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void wait_local_peer(
        const Epoch* address, Epoch epoch, int rank, Epoch timeout_ns) {
    if (static_cast<long long>(acquire_epoch(address) - epoch) >= 0) return;
    const Epoch start = timer_ns();
    do {
        for (int attempt = 0; attempt < 256; ++attempt)
            if (static_cast<long long>(acquire_epoch(address) - epoch) >= 0) return;
    } while (timer_ns() - start < timeout_ns);
    printf("MoE IPC timeout: rank %d, peer %u, cta %u, epoch %llu\n",
           rank, threadIdx.x, blockIdx.x, epoch);
    __trap();
}

__device__ __forceinline__ Epoch advance_local_epoch(Epoch* addr) {
    __shared__ Epoch next;
    if (threadIdx.x == 0) {
        Epoch e = *addr + 1;
        *addr = e;
        next = e;
    }
    __syncthreads();
    return next;
}

template <bool lamport, int kThreads = kPeerThreads>
__device__ __forceinline__ void quantize_peer_row(const __nv_bfloat16* front, int64_t stride,
        int row, bool live, int cols, int pstride, uint8_t* s_stage) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int num_warps = kThreads / 32;
    const int blocks = cols / 32;
    for (int group = warp; group < blocks; group += num_warps) {
        float x = live ? __bfloat162float(front[int64_t(row) * stride + group * 32 + lane]) : 0.f;
        float peak = fmaxf(0.f, fabsf(x));
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        uint8_t scale = gst_compute_ue8m0_from_amax(peak);
        float scaled = mxfp8_mul_ftz(x, mxfp8_inv_scale(scale));
        uint8_t q = __nv_fp8_e4m3(scaled).__x;
        s_stage[group * 32 + lane] = lamport && q == 0xff ? 0xfe : q;
        if (lane == 0) s_stage[cols + group] = lamport && scale == 0xff ? 0xfe : scale;
    }
    if (threadIdx.x < 16 && (cols + blocks + threadIdx.x) < static_cast<int>(pstride))
        s_stage[cols + blocks + threadIdx.x] = 0;
}

__global__ void front_mxfp8_quant_allgather(
        PeerWorkspace ws, const __nv_bfloat16* front, int64_t stride, int tokens,
        const int* valid, uint8_t* q, uint8_t* sf) {
    const int cols = ws.hidden / kPeers;
    const int blocks = cols / 32;
    const size_t pstride = front_peer_stride(ws.hidden);
    const int pvecs = static_cast<int>(pstride / 16);
    const int qvecs = cols / 16;
    const int cta = blockIdx.x;
    extern __shared__ __align__(16) uint8_t s_stage[];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    // Epoch state is also written by the preceding launch on this stream.
    const Epoch epoch = advance_local_epoch(ws.local_front_epoch(cta));
    const int slot = static_cast<int>(epoch & 1);
    front = pdl_acquire_ptr(front);
    valid = pdl_acquire_ptr(valid);
    const int live_limit = *valid;

    // Phase 1: Quantize each owned row and push to all 8 peers' local buffers.
    for (int row = cta; row < tokens; row += gridDim.x) {
        quantize_peer_row<false>(front, stride, row, row < live_limit, cols, pstride, s_stage);
        __syncthreads();

        const uint4* src4 = reinterpret_cast<const uint4*>(s_stage);
        const int total_pushes = kPeers * pvecs;
        for (int idx = threadIdx.x; idx < total_pushes; idx += kPeerThreads) {
            const int dst_peer = idx / pvecs;
            const int v = idx % pvecs;
            auto* dst4 = reinterpret_cast<uint4*>(ws.front_slot(dst_peer, slot, row, ws.rank));
            st_sys_u4(dst4 + v, src4[v]);
        }
        __syncthreads();
    }

    // Single one-way push barrier: signal all peers, then spin ONLY on local flags.
    if (threadIdx.x < kPeers) {
        release_epoch(ws.front_flag(threadIdx.x, slot, cta, ws.rank), epoch);
    }
    if (threadIdx.x < kPeers) {
        wait_local_peer(ws.front_flag(ws.rank, slot, cta, threadIdx.x), epoch, ws.rank, ws.timeout_ns);
    }
    __syncthreads();

    // Phase 2: Copy all 8 peers' quantized slices from LOCAL IPC buffer into (q, sf).
    const int total_qvecs = kPeers * qvecs;
    const int total_sf = kPeers * blocks;
    for (int row = cta; row < tokens; row += gridDim.x) {
        uint4* q_row = reinterpret_cast<uint4*>(q + size_t(row) * ws.hidden);
        for (int idx = threadIdx.x; idx < total_qvecs; idx += kPeerThreads) {
            const int src_peer = idx / qvecs;
            const int v = idx % qvecs;
            const auto* loc4 = reinterpret_cast<const uint4*>(ws.front_slot(ws.rank, slot, row, src_peer));
            q_row[idx] = ld_sys_u4(loc4 + v);
        }
        uint8_t* sf_row = sf + size_t(row) * total_sf;
        for (int idx = threadIdx.x; idx < total_sf; idx += kPeerThreads) {
            const int src_peer = idx / blocks;
            const int b = idx % blocks;
            const uint8_t* loc = ws.front_slot(ws.rank, slot, row, src_peer);
            uint4 svec = ld_sys_u4(reinterpret_cast<const uint4*>(loc + cols) + (b >> 4));
            sf_row[idx] = packet_byte(svec, b & 15);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// The optional initial sum preserves the unicast path's cross-vector FMA chain.
__device__ __forceinline__ float squared_norm(uint4 v, float ss = 0.f) {
    const Float8 x = unpack_bf16_vector(v);
    ss = fmaf(x.v0.x, x.v0.x, ss);
    ss = fmaf(x.v0.y, x.v0.y, ss);
    ss = fmaf(x.v1.x, x.v1.x, ss);
    ss = fmaf(x.v1.y, x.v1.y, ss);
    ss = fmaf(x.v2.x, x.v2.x, ss);
    ss = fmaf(x.v2.y, x.v2.y, ss);
    ss = fmaf(x.v3.x, x.v3.x, ss);
    return fmaf(x.v3.y, x.v3.y, ss);
}

__device__ __forceinline__ float2 normalized_pair(float2 x, float inv, float2 weight) {
    return {x.x * inv * weight.x, x.y * inv * weight.y};
}

__device__ __forceinline__ uint4 normalized_vector(
        uint4 v, float inv, uint4 weight) {
    const Float8 x = unpack_bf16_vector(v);
    const Float8 w = unpack_bf16_vector(weight);
    return pack_bf16_vector({normalized_pair(x.v0, inv, w.v0), normalized_pair(x.v1, inv, w.v1),
                             normalized_pair(x.v2, inv, w.v2), normalized_pair(x.v3, inv, w.v3)});
}

__device__ __forceinline__ uint4 normalized_vector(
        uint4 v, float inv, const __nv_bfloat16* weight) {
    return normalized_vector(v, inv, load_bf16_vector(weight));
}

__device__ __forceinline__ void store_normalized(
        __nv_bfloat16* out, uint4 v, float inv, uint4 weight) {
    store_bf16_vector(out, normalized_vector(v, inv, weight));
}

__device__ __forceinline__ void store_normalized(
        __nv_bfloat16* out, uint4 v, float inv, const __nv_bfloat16* weight) {
    store_bf16_vector(out, normalized_vector(v, inv, weight));
}

template <int kTopK>
__global__ void moe_finalize_ar_rmsnorm_1shot(
        const __grid_constant__ PeerWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps,
        __nv_bfloat16* out, int tokens, bool full_out) {
    using Reduce = cub::BlockReduce<float, kPeerThreads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float inv_rms;
    extern __shared__ __align__(16) unsigned char local_slice[];
    const int vectors = p.hidden / 8;
    const int local_vectors = vectors / kPeers;
    const int cols = p.hidden / kPeers;
    const int cta = blockIdx.x;
    const int row = cta;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const Epoch epoch = advance_local_epoch(ws.local_fin_epoch(cta));
    const int slot = static_cast<int>(epoch & 1);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    // Phase 1: Finalize full 3584-d row and push to all 8 peers.
    for (int i = threadIdx.x; i < vectors; i += kPeerThreads) {
        uint4 v = finalize_vector<kTopK>(gemm2_out, p.hidden, p.top_k, i,
                expanded_idx + row * p.top_k, scores + row * p.top_k);
        #pragma unroll
        for (int dst = 0; dst < kPeers; ++dst) {
            st_sys_u4(ws.fin_1shot_slot(dst, slot, row, ws.rank) + i, v);
        }
    }
    __syncthreads();
    if (threadIdx.x < kPeers) {
        release_epoch(ws.fin_flag(threadIdx.x, slot, cta, ws.rank), epoch);
    }
    if (threadIdx.x < kPeers) {
        wait_local_peer(ws.fin_flag(ws.rank, slot, cta, threadIdx.x), epoch, ws.rank, ws.timeout_ns);
    }
    __syncthreads();

    // Sum all peers locally. Retain either the owned slice or the full row.
    float ss = 0.f;
    for (int i = threadIdx.x; i < vectors; i += kPeerThreads) {
        Float8 sum{};
        #pragma unroll
        for (int src = 0; src < kPeers; ++src) {
            const uint4 part = ld_sys_u4(ws.fin_1shot_slot(ws.rank, slot, row, src) + i);
            sum = add_vector(sum, unpack_bf16_vector(part));
        }
        const uint4 reduced = pack_bf16_vector(sum);
        ss = squared_norm(reduced, ss);
        if (full_out) {
            reinterpret_cast<uint4*>(out)[size_t(row) * vectors + i] = reduced;
        } else if (i / local_vectors == ws.rank) {
            reinterpret_cast<uint4*>(local_slice)[i % local_vectors] = reduced;
        }
    }
    float total = Reduce(scratch).Sum(ss);
    if (threadIdx.x == 0) inv_rms = rsqrtf(total / p.hidden + eps);
    __syncthreads();

    const int output_cols = full_out ? p.hidden : cols;
    for (int i = threadIdx.x; i < output_cols; i += kPeerThreads) {
        float value = __bfloat162float(full_out ? out[size_t(row) * p.hidden + i]
            : reinterpret_cast<const __nv_bfloat16*>(local_slice)[i]);
        out[size_t(row) * output_cols + i] = __float2bfloat16_rn(
            value * inv_rms * __bfloat162float(weight[(full_out ? 0 : ws.rank * cols) + i]));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int kTopK>
__global__ void moe_finalize_ar_rmsnorm_rs(
        const __grid_constant__ PeerWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps,
        __nv_bfloat16* out, int tokens, bool full_out) {
    using Reduce = cub::BlockReduce<float, kPeerThreads>;
    __shared__ typename Reduce::TempStorage scratch;
    extern __shared__ __align__(16) unsigned char local_slices[];
    const int vectors = p.hidden / 8;
    const int local_vectors = vectors / kPeers;
    const int cols = p.hidden / kPeers;
    const int cta = blockIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const Epoch epoch = advance_local_epoch(ws.local_fin_epoch(cta));
    const int slot = static_cast<int>(epoch & 1);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    // Phase 1 (Reduce-Scatter): Push each 448-col slice ONLY to its owning peer!
    // Cuts NVLink volume by 8x compared to 1-shot AllReduce.
    for (int row = cta; row < tokens; row += gridDim.x) {
        for (int i = threadIdx.x; i < vectors; i += kPeerThreads) {
            uint4 v = finalize_vector<kTopK>(gemm2_out, p.hidden, p.top_k, i,
                expanded_idx + row * p.top_k, scores + row * p.top_k);
            const int dst_peer = i / local_vectors;
            const int local_i = i % local_vectors;
            st_sys_u4(ws.fin_rs_slot(dst_peer, slot, row, ws.rank) + local_i, v);
        }
    }
    __syncthreads();
    if (threadIdx.x < kPeers) {
        release_epoch(ws.fin_flag(threadIdx.x, slot, cta, ws.rank), epoch);
    }
    if (threadIdx.x < kPeers) {
        wait_local_peer(ws.fin_flag(ws.rank, slot, cta, threadIdx.x), epoch, ws.rank, ws.timeout_ns);
    }
    __syncthreads();

    // Phase 2: Sum own 448-col slice from local buffer, keep in SMEM, push 4B partial_ss.
    int local_row_idx = 0;
    for (int row = cta; row < tokens; row += gridDim.x, ++local_row_idx) {
        float ss = 0.f;
        uint4* s_row = reinterpret_cast<uint4*>(local_slices) + local_row_idx * local_vectors;
        for (int i = threadIdx.x; i < local_vectors; i += kPeerThreads) {
            Float8 sum{};
            #pragma unroll
            for (int src = 0; src < kPeers; ++src) {
                const uint4 part = ld_sys_u4(ws.fin_rs_slot(ws.rank, slot, row, src) + i);
                sum = add_vector(sum, unpack_bf16_vector(part));
            }
            const uint4 reduced = pack_bf16_vector(sum);
            ss = squared_norm(reduced, ss);
            s_row[i] = reduced;
        }
        float part_ss = Reduce(scratch).Sum(ss);
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int dst = 0; dst < kPeers; ++dst) {
                st_sys_f32(ws.fin_ss_slot(dst, slot, row, ws.rank), part_ss);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < kPeers) {
        release_epoch(ws.fin_ss_flag(threadIdx.x, slot, cta, ws.rank), epoch);
    }
    if (threadIdx.x < kPeers) {
        wait_local_peer(ws.fin_ss_flag(ws.rank, slot, cta, threadIdx.x), epoch, ws.rank, ws.timeout_ns);
    }
    __syncthreads();

    // Normalize the owned slice; full output then gathers normalized columns.
    local_row_idx = 0;
    for (int row = cta; row < tokens; row += gridDim.x, ++local_row_idx) {
        float total_ss = 0.f;
        #pragma unroll
        for (int src = 0; src < kPeers; ++src) {
            total_ss += ld_sys_f32(ws.fin_ss_slot(ws.rank, slot, row, src));
        }
        const float inv_rms = rsqrtf(total_ss / p.hidden + eps);
        const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const uint4*>(local_slices) + local_row_idx * local_vectors);
        for (int i = threadIdx.x; i < local_vectors; i += kPeerThreads) {
            const uint4 v = normalized_vector(load_bf16_vector(s_bf16 + i * 8), inv_rms,
                                               weight + ws.rank * cols + i * 8);
            if (full_out) {
                #pragma unroll
                for (int dst = 0; dst < kPeers; ++dst)
                    st_sys_u4(ws.fin_full_slot(dst, slot, row) + ws.rank * local_vectors + i, v);
            } else {
                reinterpret_cast<uint4*>(out)[size_t(row) * local_vectors + i] = v;
            }
        }
    }
    if (full_out) {
        __syncthreads();
        if (threadIdx.x < kPeers)
            release_epoch(ws.fin_full_flag(threadIdx.x, slot, cta, ws.rank), epoch);
        if (threadIdx.x < kPeers)
            wait_local_peer(ws.fin_full_flag(ws.rank, slot, cta, threadIdx.x), epoch, ws.rank, ws.timeout_ns);
        __syncthreads();
        for (int row = cta; row < tokens; row += gridDim.x)
            for (int i = threadIdx.x; i < vectors; i += kPeerThreads)
                reinterpret_cast<uint4*>(out)[size_t(row) * vectors + i] =
                    ld_sys_u4(ws.fin_full_slot(ws.rank, slot, row) + i);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// The fence-free protocol assumes visibility between multicast and unicast
// mappings. PTX does not guarantee ordering across these virtual aliases.
// All ranks submit the same sequence on an ordered stream. A consumer clears
// its own packets before returning. To reuse a half two calls later, a rank
// must first observe every peer in the intervening call, even if its size
// changed. This implies all peers finished consuming the previous use.
constexpr int kNvlsGrid = 512;
constexpr int kNvlsSlots = 2;
constexpr int kFinOneShot = 128;
constexpr int kFinRow448OneShot = 256;
constexpr int kClusterMaxRows = 21;
constexpr int kFinOneShotThreads = 512;
constexpr int kFin2ShotThreads = kPeerThreads;
constexpr int kMaxRowSplits = 16;
constexpr uint64_t kFinPartEmpty = 0xffffffff00000000ull;
constexpr int kArThreads = 1024;
constexpr int kArOneShotThreads = 128;
constexpr int kArOneShotBytes = 512 * 1024;
// A co-resident AllReduce (max_ctas > 0) shares the SMs with an overlapped
// kernel, so its one-shot pull saturates earlier than the full-grid launch.
// The one-shot staging buffer stays sized by kArOneShotBytes, which bounds both.
constexpr int kCoResArOneShotBytes = 256 * 1024;
static_assert(kCoResArOneShotBytes <= kArOneShotBytes,
              "co-resident one-shot payload must fit the one-shot staging buffer");
constexpr int kResidualHidden = 7168;
constexpr unsigned kBfEmpty = 0x80008000u;
constexpr int kAttnResMaxSplits = 4;
constexpr int kAttnResSplitRows = 64;
constexpr int kAttnResFields = 19;  // Nine (ssq, dot) pairs and mixed-row ssq.

// The caller admits only positive token counts up to grid_cap. Keeping the
// geometry in one place makes launch and resident-capacity checks identical.
struct FinOneShotConfig {
    int splits = 1, threads = kFinOneShotThreads, grid = 0;
    size_t smem = 0;

    __host__ FinOneShotConfig(int tokens, int vecs, int grid_cap) {
        if (tokens <= 0) return;
        if (tokens <= 32 && vecs <= kFinOneShotThreads) {
            grid = tokens;
            return;
        }
        const int target_threads = tokens == 1 ? 32 : tokens <= 8 ? 64 :
                                   tokens <= 16 ? 128 : tokens <= 32 ? 256 : 512;
        const int target = (vecs + target_threads - 1) / target_threads;
        splits = std::max(1, std::min({target, kMaxRowSplits, vecs, grid_cap / tokens}));
        if (tokens > 32) splits = 1;
        grid = tokens * splits;
        const int max_slice = (vecs + splits - 1) / splits;
        threads = 32;
        while (threads < max_slice && threads < kFinOneShotThreads) threads *= 2;
        smem = size_t(std::max(0, max_slice - threads)) * sizeof(uint4);
    }
};

struct alignas(128) McSem {
    int32_t rel;
};

struct NvlsControl {
    PhaseCounter front, fin1, fin2, ar1, ar2;
    uint32_t shared_ar_seq, shared_ag_seq;
    // Local allocation only: these packets are never exported or multicast.
    uint64_t fin1_part_ss[kFinOneShot][kMaxRowSplits];
    uint64_t attn_part[3][kAttnResSplitRows][kAttnResMaxSplits][kAttnResFields];
    uint64_t attn_ar_ready[kNvlsGrid];
};

struct NvlsSemaphores {
    McSem fin_ready[kNvlsSlots][kNvlsGrid];
    McSem ag_pull_ready[kNvlsSlots][kNvlsGrid];
    // A peer must pass done before it can enter ready again, and vice versa.
    McSem ar_ready[kNvlsGrid], ar_done[kNvlsGrid];
};

struct NvlsBuffer {
    size_t offset, slot_bytes;
    template <class T>
    __device__ T* at(uint8_t* mapping, int slot) const {
        return reinterpret_cast<T*>(mapping + offset + slot * slot_bytes);
    }
};

struct NvlsWorkspace {
    uint8_t* peers[kPeers]{};
    uint8_t *local, *mc;
    NvlsControl* ctrl;
    int rank, hidden;
    Epoch timeout_ns;
    NvlsBuffer front, fin1, rs, ss, fin_full, ar1, ar_in, ar_out;
    NvlsBuffer ag_pull;
    size_t off_ag;

    size_t layout(int capacity, int h) {
        hidden = h;
        size_t end = (sizeof(NvlsSemaphores) + 127) & ~size_t(127);
        auto reserve = [&](size_t bytes) {
            NvlsBuffer buf{end, (bytes + 15) & ~size_t(15)};
            end += kNvlsSlots * buf.slot_bytes;
            return buf;
        };
        front = reserve(capacity * kPeers * front_peer_stride(h));
        fin1 = reserve(size_t(std::min(capacity, kFinRow448OneShot)) * kPeers * h * 2);
        rs = reserve(size_t(capacity) * h * 2);
        ss = reserve(size_t(capacity) * kPeers * sizeof(float));
        fin_full = reserve(size_t(capacity) * h * sizeof(__nv_bfloat16));
        size_t ar_bytes = size_t(capacity) * kResidualHidden * 2;
        ar1 = reserve(kPeers * std::min(ar_bytes, size_t(kArOneShotBytes)));
        ar_in = reserve(ar_bytes);
        ar_out = reserve(ar_bytes);
        ag_pull = reserve(size_t(capacity) * kMaxAgCols * sizeof(__nv_bfloat16));
        off_ag = (end + 127) & ~size_t(127);
        return off_ag + GatherWorkspace::bytes(capacity);
    }

    __device__ NvlsControl& control() const { return *ctrl; }
    __device__ NvlsSemaphores& semaphores() const { return *reinterpret_cast<NvlsSemaphores*>(local); }
};

__device__ __forceinline__ void multicast_store(uint4* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // PTX vector multicast stores use floating-point types. Reinterpret the
    // four words without conversion, including arbitrary FP8 payload bytes.
    asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(dst), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
           "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
#else
    __trap();
#endif
}

template <bool kUseMc>
__device__ __forceinline__ void push_vector(
        uint8_t* mc, uint8_t* const* peers, int rank, size_t offset, uint4 v) {
    if constexpr (kUseMc) {
        multicast_store(reinterpret_cast<uint4*>(mc + offset), v);
    } else {
        #pragma unroll
        for (int p = 0; p < kPeers; ++p)
            st_sys_u4(reinterpret_cast<uint4*>(peers[(rank + p) & 7] + offset), v);
    }
}

__device__ __forceinline__ uint4 multicast_sum(const uint4* src) {
    uint4 v{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
#else
    __trap();
#endif
    return v;
}

__device__ __forceinline__ uint32_t load_phase(const PhaseCounter& ctr) {
    uint32_t phase;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(phase) : "l"(&ctr.phase) : "memory");
    return phase;
}

__device__ __forceinline__ void finish_phase(
        PhaseCounter& ctr, uint32_t phase, uint32_t* extra_seq = nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(&ctr.arrived) : "memory");
        if (old == gridDim.x * gridDim.y * gridDim.z - 1) {
            // PDL consumers reload after griddepcontrol.wait, so no CTA from
            // the next launch can race this reset, even if its grid changes.
            // Never reuse a generation or the unpublished packet generation.
            if (phase == 0xfffffffeu) __trap();
            ctr.arrived = 0;
            if (extra_seq != nullptr) {
                uint32_t cur_seq;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(cur_seq) : "l"(extra_seq) : "memory");
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(extra_seq), "r"(cur_seq + 1u) : "memory");
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(&ctr.phase), "r"(phase + 1u) : "memory");
        }
    }
}

__device__ __forceinline__ void mc_barrier_rel_acq(NvlsWorkspace ws, McSem& sem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        auto* local = &sem.rel;
        auto* mc = ws.mc + (reinterpret_cast<uint8_t*>(local) - ws.local);
        // Starting at zero, publish one credit everywhere and debit eight
        // locally. Each CTA synchronizes only the data it owns on every rank.
        asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;" :: "l"(mc) : "memory");
        int old;
        asm volatile("atom.acquire.sys.global.add.s32 %0, [%1], -8;"
                     : "=r"(old) : "l"(local) : "memory");
        if (old < kPeers) {
            const Epoch start = timer_ns();
            int balance;
            do {
                #pragma unroll 1
                for (int attempt = 0; attempt < 256; ++attempt) {
                    asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                                 : "=r"(balance) : "l"(local) : "memory");
                    if (balance >= 0) break;
                }
                if (balance >= 0) break;
                if (timer_ns() - start >= ws.timeout_ns) __trap();
            } while (true);
        }
    }
    __syncthreads();
#else
    __trap();
#endif
}

__device__ __forceinline__ unsigned sanitize_pair(unsigned v) {
    if ((v & 0xffff) == 0x8000) v &= 0xffff0000;
    if ((v >> 16) == 0x8000) v &= 0xffff;
    return v;
}

__device__ __forceinline__ uint4 sanitize_vector(uint4 v) {
    return make_uint4(sanitize_pair(v.x), sanitize_pair(v.y), sanitize_pair(v.z), sanitize_pair(v.w));
}

template <bool bf16>
__device__ __forceinline__ bool ready_word(unsigned v) {
    if constexpr (bf16) return (v & 0xffff) != 0x8000 && (v >> 16) != 0x8000;
    return v != ~0u;
}

template <bool bf16>
__device__ __forceinline__ bool vector_ready(uint4 v) {
    return ready_word<bf16>(v.x) && ready_word<bf16>(v.y) &&
           ready_word<bf16>(v.z) && ready_word<bf16>(v.w);
}

__device__ __forceinline__ void refill(uint4* ptr, unsigned empty) {
    asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(ptr), "r"(empty) : "memory");
}

template <bool kRefillNow = true>
__device__ __forceinline__ uint4 wait_vector(uint4* ptr, Epoch timeout) {
    uint4 v = ld_sys_u4(ptr);
    if (!vector_ready<false>(v)) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                v = ld_sys_u4(ptr);
                if (vector_ready<false>(v)) break;
            }
            if (vector_ready<false>(v)) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    if constexpr (kRefillNow) refill(ptr, ~0u);
    return v;
}

template <bool kRefillNow = true>
__device__ __forceinline__ uint4 wait_bf16_vector(uint4* ptr, Epoch timeout) {
    uint4 v = ld_sys_u4(ptr);
    if (!vector_ready<true>(v)) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                v = ld_sys_u4(ptr);
                if (vector_ready<true>(v)) break;
            }
            if (vector_ready<true>(v)) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    if constexpr (kRefillNow) refill(ptr, kBfEmpty);
    return v;
}

template <bool kRefillNow = true>
__device__ __forceinline__ uint4 sum_peers(uint4* src, int peer_stride, Epoch timeout) {
    static_assert(kPeers == 8, "unrolled register peer load requires 8 peers");
    uint4 p0, p1, p2, p3, p4, p5, p6, p7;
    p0 = ld_sys_u4(src + 0 * peer_stride);
    p1 = ld_sys_u4(src + 1 * peer_stride);
    p2 = ld_sys_u4(src + 2 * peer_stride);
    p3 = ld_sys_u4(src + 3 * peer_stride);
    p4 = ld_sys_u4(src + 4 * peer_stride);
    p5 = ld_sys_u4(src + 5 * peer_stride);
    p6 = ld_sys_u4(src + 6 * peer_stride);
    p7 = ld_sys_u4(src + 7 * peer_stride);
    uint32_t pending =
        (vector_ready<true>(p0) ? 0u : 1u) |
        (vector_ready<true>(p1) ? 0u : 2u) |
        (vector_ready<true>(p2) ? 0u : 4u) |
        (vector_ready<true>(p3) ? 0u : 8u) |
        (vector_ready<true>(p4) ? 0u : 16u) |
        (vector_ready<true>(p5) ? 0u : 32u) |
        (vector_ready<true>(p6) ? 0u : 64u) |
        (vector_ready<true>(p7) ? 0u : 128u);
    if (pending) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                if (pending & 1u) { p0 = ld_sys_u4(src + 0 * peer_stride); if (vector_ready<true>(p0)) pending &= ~1u; }
                if (pending & 2u) { p1 = ld_sys_u4(src + 1 * peer_stride); if (vector_ready<true>(p1)) pending &= ~2u; }
                if (pending & 4u) { p2 = ld_sys_u4(src + 2 * peer_stride); if (vector_ready<true>(p2)) pending &= ~4u; }
                if (pending & 8u) { p3 = ld_sys_u4(src + 3 * peer_stride); if (vector_ready<true>(p3)) pending &= ~8u; }
                if (pending & 16u) { p4 = ld_sys_u4(src + 4 * peer_stride); if (vector_ready<true>(p4)) pending &= ~16u; }
                if (pending & 32u) { p5 = ld_sys_u4(src + 5 * peer_stride); if (vector_ready<true>(p5)) pending &= ~32u; }
                if (pending & 64u) { p6 = ld_sys_u4(src + 6 * peer_stride); if (vector_ready<true>(p6)) pending &= ~64u; }
                if (pending & 128u) { p7 = ld_sys_u4(src + 7 * peer_stride); if (vector_ready<true>(p7)) pending &= ~128u; }
                if (!pending) break;
            }
            if (!pending) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    if constexpr (kRefillNow) {
        #pragma unroll
        for (int p = 0; p < kPeers; ++p) refill(src + p * peer_stride, kBfEmpty);
    }
    Float8 sum = unpack_bf16_vector(p0);
    sum = add_vector(sum, unpack_bf16_vector(p1));
    sum = add_vector(sum, unpack_bf16_vector(p2));
    sum = add_vector(sum, unpack_bf16_vector(p3));
    sum = add_vector(sum, unpack_bf16_vector(p4));
    sum = add_vector(sum, unpack_bf16_vector(p5));
    sum = add_vector(sum, unpack_bf16_vector(p6));
    sum = add_vector(sum, unpack_bf16_vector(p7));
    return pack_bf16_vector(sum);
}

__device__ __forceinline__ void push_remote_peers(uint8_t* const* peers, int rank, size_t offset, uint4 v) {
    #pragma unroll
    for (int p = 1; p < kPeers; ++p) {
        const int peer = (rank + p) & 7;
        auto* dst = reinterpret_cast<uint4*>(peers[peer] + offset);
        st_sys_u4(dst, v);
    }
}

template <bool kRefillNow = true>
__device__ __forceinline__ uint4 sum_peers_skip_self(
        uint4* src, int peer_stride, uint4 self_v, int rank, Epoch timeout) {
    static_assert(kPeers == 8, "unrolled register peer load requires 8 peers");
    uint4 p0, p1, p2, p3, p4, p5, p6, p7;
    p0 = (0 == rank) ? self_v : ld_sys_u4(src + 0 * peer_stride);
    p1 = (1 == rank) ? self_v : ld_sys_u4(src + 1 * peer_stride);
    p2 = (2 == rank) ? self_v : ld_sys_u4(src + 2 * peer_stride);
    p3 = (3 == rank) ? self_v : ld_sys_u4(src + 3 * peer_stride);
    p4 = (4 == rank) ? self_v : ld_sys_u4(src + 4 * peer_stride);
    p5 = (5 == rank) ? self_v : ld_sys_u4(src + 5 * peer_stride);
    p6 = (6 == rank) ? self_v : ld_sys_u4(src + 6 * peer_stride);
    p7 = (7 == rank) ? self_v : ld_sys_u4(src + 7 * peer_stride);
    uint32_t pending =
        ((0 == rank) || vector_ready<true>(p0) ? 0u : 1u) |
        ((1 == rank) || vector_ready<true>(p1) ? 0u : 2u) |
        ((2 == rank) || vector_ready<true>(p2) ? 0u : 4u) |
        ((3 == rank) || vector_ready<true>(p3) ? 0u : 8u) |
        ((4 == rank) || vector_ready<true>(p4) ? 0u : 16u) |
        ((5 == rank) || vector_ready<true>(p5) ? 0u : 32u) |
        ((6 == rank) || vector_ready<true>(p6) ? 0u : 64u) |
        ((7 == rank) || vector_ready<true>(p7) ? 0u : 128u);
    if (pending) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                if ((pending & 1u) && (0 != rank)) { p0 = ld_sys_u4(src + 0 * peer_stride); if (vector_ready<true>(p0)) pending &= ~1u; }
                if ((pending & 2u) && (1 != rank)) { p1 = ld_sys_u4(src + 1 * peer_stride); if (vector_ready<true>(p1)) pending &= ~2u; }
                if ((pending & 4u) && (2 != rank)) { p2 = ld_sys_u4(src + 2 * peer_stride); if (vector_ready<true>(p2)) pending &= ~4u; }
                if ((pending & 8u) && (3 != rank)) { p3 = ld_sys_u4(src + 3 * peer_stride); if (vector_ready<true>(p3)) pending &= ~8u; }
                if ((pending & 16u) && (4 != rank)) { p4 = ld_sys_u4(src + 4 * peer_stride); if (vector_ready<true>(p4)) pending &= ~16u; }
                if ((pending & 32u) && (5 != rank)) { p5 = ld_sys_u4(src + 5 * peer_stride); if (vector_ready<true>(p5)) pending &= ~32u; }
                if ((pending & 64u) && (6 != rank)) { p6 = ld_sys_u4(src + 6 * peer_stride); if (vector_ready<true>(p6)) pending &= ~64u; }
                if ((pending & 128u) && (7 != rank)) { p7 = ld_sys_u4(src + 7 * peer_stride); if (vector_ready<true>(p7)) pending &= ~128u; }
                if (!pending) break;
            }
            if (!pending) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    if constexpr (kRefillNow) {
        #pragma unroll
        for (int p = 0; p < kPeers; ++p) {
            if (p != rank) refill(src + p * peer_stride, kBfEmpty);
        }
    }
    Float8 sum = unpack_bf16_vector(p0);
    sum = add_vector(sum, unpack_bf16_vector(p1));
    sum = add_vector(sum, unpack_bf16_vector(p2));
    sum = add_vector(sum, unpack_bf16_vector(p3));
    sum = add_vector(sum, unpack_bf16_vector(p4));
    sum = add_vector(sum, unpack_bf16_vector(p5));
    sum = add_vector(sum, unpack_bf16_vector(p6));
    sum = add_vector(sum, unpack_bf16_vector(p7));
    return pack_bf16_vector(sum);
}

template <bool kUseMc, int kFixedVecs = 0>
__global__ __launch_bounds__(kFixedVecs == 29 ? kFront448Threads : kPeerThreads, 1)
void front_mxfp8_quant_allgather_nvls(
        const __grid_constant__ NvlsWorkspace ws, const __nv_bfloat16* x, int64_t stride, int tokens,
        const int* valid, uint8_t* q, uint8_t* sf) {
    auto& ctr = ws.control().front;
    uint32_t phase = load_phase(ctr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    // The preceding PDL launch can still be in finish_phase at kernel entry.
    // griddepcontrol.wait waits for prerequisite grids to complete, including
    // their post-trigger tail; only then is the phase snapshot authoritative.
    phase = load_phase(ctr);
#endif
    x = pdl_acquire_ptr(x);
    valid = pdl_acquire_ptr(valid);
    const int valid_tokens = *valid;
    const int slot = phase & 1;
    static_assert(kFixedVecs == 0 || kFixedVecs == 29);
    static_assert((448 + 14 + 15) / 16 == 29);
    const int cols = kFixedVecs ? 448 : ws.hidden / kPeers, blocks = cols / 32;
    const int vecs = kFixedVecs ? kFixedVecs : front_peer_stride(ws.hidden) / 16;
    constexpr int kThreads = kFixedVecs == 29 ? kFront448Threads : kPeerThreads;
    extern __shared__ __align__(16) uint8_t stage[];
    for (int row = blockIdx.x; row < tokens; row += gridDim.x) {
        quantize_peer_row<true, kThreads>(x, stride, row, row < valid_tokens, cols, vecs * 16, stage);
        __syncthreads();
        const size_t offset = ws.front.offset + slot * ws.front.slot_bytes +
            size_t(row * kPeers + ws.rank) * vecs * sizeof(uint4);
        if constexpr (kUseMc) {
            for (int i = threadIdx.x; i < vecs; i += kThreads)
                push_vector<true>(ws.mc, ws.peers, ws.rank, offset + i * sizeof(uint4),
                                  reinterpret_cast<uint4*>(stage)[i]);
        } else {
            const int self_pkt = row * kPeers + ws.rank;
            const int qvecs = cols / 16;
            for (int i = threadIdx.x; i < vecs; i += kThreads) {
                const uint4 v = reinterpret_cast<uint4*>(stage)[i];
                push_remote_peers(ws.peers, ws.rank, offset + i * sizeof(uint4), v);
                if (i < qvecs) reinterpret_cast<uint4*>(q)[self_pkt * qvecs + i] = v;
            }
            for (int b = threadIdx.x; b < blocks; b += kThreads)
                sf[self_pkt * blocks + b] = stage[cols + b];
        }
        if (row + gridDim.x < tokens) __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    // The fixed shape assigns a packet to a warp; the generic shape assigns
    // a vector to a thread. Refill must use the same owners as receive.
    const int first = kFixedVecs ? blockIdx.x * (kThreads / 32) + warp : blockIdx.x * kThreads + threadIdx.x;
    const int step = gridDim.x * (kFixedVecs ? kThreads / 32 : kThreads);
    const int count = tokens * kPeers * (kFixedVecs ? 1 : vecs);
    auto* local = ws.front.at<uint4>(ws.local, slot);
    for (int i = first; i < count; i += step) {
        if constexpr (kFixedVecs == 29) {
            const int packet = i;
            if constexpr (!kUseMc) {
                if ((packet & (kPeers - 1)) == ws.rank) continue;
            }
            uint4 v{};
            if (lane < 29) v = wait_vector<false>(local + packet * 29 + lane, ws.timeout_ns);
            if (lane < 28) reinterpret_cast<uint4*>(q)[packet * 28 + lane] = v;
            const unsigned x0 = __shfl_sync(0xffffffffu, v.x, 28);
            const unsigned x1 = __shfl_sync(0xffffffffu, v.y, 28);
            const unsigned x2 = __shfl_sync(0xffffffffu, v.z, 28);
            const unsigned x3 = __shfl_sync(0xffffffffu, v.w, 28);
            if (lane < 7) {
                const unsigned scales = lane < 2 ? x0 : lane < 4 ? x1 : lane < 6 ? x2 : x3;
                reinterpret_cast<uint16_t*>(sf)[packet * 7 + lane] = uint16_t(scales >> (16 * (lane & 1)));
            }
        } else {
            const int packet = i / vecs, word = i % vecs;
            if constexpr (!kUseMc) {
                if ((packet & (kPeers - 1)) == ws.rank) continue;
            }
            uint4 v = wait_vector<false>(local + i, ws.timeout_ns);
            if (word < cols / 16) {
                reinterpret_cast<uint4*>(q)[packet * (cols / 16) + word] = v;
            } else {
                int base = (word - cols / 16) * 16;
                if (blocks % 2 == 0 && (reinterpret_cast<uintptr_t>(sf) & 1) == 0) {
                    for (int j = 0; j < 16 && base + j < blocks; j += 2) {
                        const uint16_t pair = uint16_t(packet_byte(v, j)) |
                                              (uint16_t(packet_byte(v, j + 1)) << 8);
                        reinterpret_cast<uint16_t*>(sf)[(packet * blocks + base + j) / 2] = pair;
                    }
                } else {
                    for (int j = 0; j < 16 && base + j < blocks; ++j)
                        sf[packet * blocks + base + j] = packet_byte(v, j);
                }
            }
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (!kFixedVecs || lane < 29) {
        for (int i = first; i < count; i += step) {
            if constexpr (!kUseMc) {
                const int packet = kFixedVecs ? i : (i / vecs);
                if ((packet & (kPeers - 1)) == ws.rank) continue;
            }
            refill(local + (kFixedVecs ? i * 29 + lane : i), ~0u);
        }
    }
    finish_phase(ctr, phase);
}

__device__ __forceinline__ float wait_partial(float* ptr, Epoch timeout) {
    float v = ld_sys_f32(ptr);
    if (__float_as_uint(v) == 0x80000000u) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                v = ld_sys_f32(ptr);
                if (__float_as_uint(v) != 0x80000000u) break;
            }
            if (__float_as_uint(v) != 0x80000000u) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    asm volatile("st.global.f32 [%0], %1;" :: "l"(ptr), "f"(__uint_as_float(0x80000000u)) : "memory");
    return v;
}

__device__ __forceinline__ void publish_fin_partial(uint64_t* ptr, uint32_t phase, float ss) {
    const uint64_t pkt = (uint64_t(phase) << 32) | uint64_t(__float_as_uint(ss));
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(pkt) : "memory");
}

__device__ __forceinline__ float wait_fin_partial(const uint64_t* ptr, uint32_t phase, Epoch timeout) {
    uint64_t pkt;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(pkt) : "l"(ptr) : "memory");
    if (uint32_t(pkt >> 32) != phase) {
        const Epoch start = timer_ns();
        do {
            #pragma unroll 1
            for (int attempt = 0; attempt < 256; ++attempt) {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(pkt) : "l"(ptr) : "memory");
                if (uint32_t(pkt >> 32) == phase) break;
            }
            if (uint32_t(pkt >> 32) == phase) break;
            if (timer_ns() - start >= timeout) __trap();
        } while (true);
    }
    return __uint_as_float(uint32_t(pkt));
}

// Each sender writes one sum into every peer's shared memory. The transaction
// barrier keeps that storage alive until all incoming stores have completed.
template <int kClusterSize, int kWarps>
struct ClusterRowSum {
    uint64_t m_full[1];
    float m_warp_sums[kWarps];
    float m_cta_sums[kClusterSize];

    __device__ __forceinline__ void init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) {
            const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&m_full[0]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(bar), "r"(kClusterSize * unsigned(sizeof(float))) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
    }

    __device__ __forceinline__ float sum(float ss, int sender, Epoch timeout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        const int tid = threadIdx.x;
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, mask);
        if ((tid & 31) == 0) m_warp_sums[tid / 32] = ss;
        __syncthreads();
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&m_full[0]));
        if (tid < kClusterSize) {
            float cta_sum = 0.f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) cta_sum += m_warp_sums[w];
            unsigned dst, remote_bar;
            const unsigned src = static_cast<unsigned>(__cvta_generic_to_shared(&m_cta_sums[sender]));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(dst) : "r"(src), "r"(tid));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(remote_bar) : "r"(bar), "r"(tid));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                         :: "r"(dst), "r"(__float_as_uint(cta_sum)), "r"(remote_bar) : "memory");
        }
        unsigned ready;
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(ready) : "r"(bar) : "memory");
        if (!ready) {
            const Epoch start = timer_ns();
            do {
                #pragma unroll 1
                for (int attempt = 0; attempt < 256; ++attempt) {
                    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; "
                                 "selp.u32 %0, 1, 0, p; }" : "=r"(ready) : "r"(bar) : "memory");
                    if (ready) break;
                }
                if (ready) break;
                if (timer_ns() - start >= timeout) __trap();
            } while (true);
        }
        float total = 0.f;
        #pragma unroll
        for (int c = 0; c < kClusterSize; ++c) total += m_cta_sums[c];
        return total;
#else
        __trap();
        return 0.f;
#endif
    }
};

template <int kTopK, bool kTriggerAfterPush, bool kUseMc>
__global__ __cluster_dims__(1, 7, 1) __launch_bounds__(64, 1)
void moe_finalize_ar_rmsnorm_nvls_1shot_cluster(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps, __nv_bfloat16* out, int tokens, bool full_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ ClusterRowSum<7, 2> row_sum;
    row_sum.init();
    const int tid = threadIdx.x, row = blockIdx.x;
    __shared__ int row_idx[kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        if (row < tokens && tid < kTopK) {
            row_idx[tid] = p.expanded_idx[row * p.top_k + tid];
            row_scores[tid] = p.scores[row * p.top_k + tid];
        }
        __syncthreads();
    }
    cudaGridDependencySynchronize();
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    auto& ctr = ws.control().fin1;
    const uint32_t phase = load_phase(ctr);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const int slot = phase & 1;
    const int col = blockIdx.y * 64 + tid;
    const int vecs = p.hidden / 8, local_vecs = vecs / kPeers;
    const int begin = ws.rank * local_vecs;
    if constexpr (kTopK > 0) {
        expanded_idx = row_idx;
        scores = row_scores;
    } else {
        expanded_idx += row * p.top_k;
        scores += row * p.top_k;
    }
    uint4 v = finalize_vector<kTopK, 16>(gemm2_out, p.hidden, p.top_k, col, expanded_idx, scores);
    const size_t offset = ws.fin1.offset + slot * ws.fin1.slot_bytes +
        size_t((row * kPeers + ws.rank) * vecs + col) * sizeof(uint4);
    if constexpr (kUseMc) {
        push_vector<true>(ws.mc, ws.peers, ws.rank, offset, sanitize_vector(v));
    } else {
        push_remote_peers(ws.peers, ws.rank, offset, sanitize_vector(v));
    }
    const uint4 w_vec = load_bf16_vector(weight + col * 8);
    if constexpr (kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();
    auto* local = ws.fin1.at<uint4>(ws.local, slot) + row * kPeers * vecs;
    if constexpr (kUseMc) {
        v = sum_peers<false>(local + col, vecs, ws.timeout_ns);
    } else {
        v = sum_peers_skip_self<false>(local + col, vecs, v, ws.rank, ws.timeout_ns);
    }
    const float total = row_sum.sum(squared_norm(v), blockIdx.y, ws.timeout_ns);
    const float inv = rsqrtf(total / p.hidden + eps);
    if (full_out || (begin <= col && col < begin + local_vecs)) {
        const size_t output_i = full_out ? size_t(row) * vecs + col
                                        : size_t(row) * local_vecs + col - begin;
        store_normalized(out + output_i * 8, v, inv, w_vec);
    }
    if constexpr (!kTriggerAfterPush) {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    #pragma unroll
    for (int peer = 0; peer < kPeers; ++peer) {
        if constexpr (kUseMc) {
            refill(local + col + peer * vecs, kBfEmpty);
        } else if (peer != ws.rank) {
            refill(local + col + peer * vecs, kBfEmpty);
        }
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

template <int kTopK, bool kTriggerAfterPush, bool kUseMc, int kClusterSize>
__global__ __cluster_dims__(1, kClusterSize, 1)
__launch_bounds__(((448 / kClusterSize + 31) / 32) * 32, 1)
void moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps, __nv_bfloat16* out, int tokens, bool full_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert(kClusterSize == 4 || kClusterSize == 2);
    constexpr int kColsPerCta = 448 / kClusterSize;
    constexpr int kThreads = ((kColsPerCta + 31) / 32) * 32;
    constexpr int kWarps = kThreads / 32;
    constexpr int kLoadBatch = kClusterSize == 4 ? 16 : 8;
    __shared__ ClusterRowSum<kClusterSize, kWarps> row_sum;
    row_sum.init();
    const int tid = threadIdx.x, row = blockIdx.x;
    const bool active = (kColsPerCta == kThreads) || (tid < kColsPerCta);
    const int col = blockIdx.y * kColsPerCta + tid;
    const uint4 w_vec = active ? load_bf16_vector(weight + col * 8) : make_uint4(0, 0, 0, 0);
    __shared__ int row_idx[kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        if (row < tokens && tid < kTopK) {
            row_idx[tid] = p.expanded_idx[row * p.top_k + tid];
            row_scores[tid] = p.scores[row * p.top_k + tid];
        }
        __syncthreads();
    }
    cudaGridDependencySynchronize();
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    auto& ctr = ws.control().fin1;
    const uint32_t phase = load_phase(ctr);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const int slot = phase & 1;
    constexpr int vecs = 448, local_vecs = vecs / kPeers;
    const int begin = ws.rank * local_vecs;
    if constexpr (kTopK > 0) {
        expanded_idx = row_idx;
        scores = row_scores;
    } else {
        expanded_idx += row * p.top_k;
        scores += row * p.top_k;
    }
    uint4 v{};
    if (active) {
        v = finalize_vector<kTopK, kLoadBatch>(
            gemm2_out, p.hidden, p.top_k, col, expanded_idx, scores);
        const size_t offset = ws.fin1.offset + slot * ws.fin1.slot_bytes +
            size_t((row * kPeers + ws.rank) * vecs + col) * sizeof(uint4);
        if constexpr (kUseMc) {
            push_vector<true>(ws.mc, ws.peers, ws.rank, offset, sanitize_vector(v));
        } else {
            push_remote_peers(ws.peers, ws.rank, offset, sanitize_vector(v));
        }
    }
    if constexpr (kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();
    auto* local = ws.fin1.at<uint4>(ws.local, slot) + row * kPeers * vecs;
    float ss = 0.f;
    if (active) {
        if constexpr (kUseMc) {
            v = sum_peers<false>(local + col, vecs, ws.timeout_ns);
        } else {
            v = sum_peers_skip_self<false>(local + col, vecs, v, ws.rank, ws.timeout_ns);
        }
        ss = squared_norm(v);
    }
    const float total = row_sum.sum(ss, blockIdx.y, ws.timeout_ns);
    const float inv = rsqrtf(total / p.hidden + eps);
    if (active && (full_out || (begin <= col && col < begin + local_vecs))) {
        const size_t output_i = full_out ? size_t(row) * vecs + col
                                        : size_t(row) * local_vecs + col - begin;
        store_normalized(out + output_i * 8, v, inv, w_vec);
    }
    if constexpr (!kTriggerAfterPush) {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    if (active) {
        #pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
            if constexpr (kUseMc) {
                refill(local + col + peer * vecs, kBfEmpty);
            } else if (peer != ws.rank) {
                refill(local + col + peer * vecs, kBfEmpty);
            }
        }
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

template <int kTopK, bool kTriggerAfterPush, bool kUseMc>
__global__ __launch_bounds__(448, 1)
void moe_finalize_ar_rmsnorm_nvls_1shot_row448(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps, __nv_bfloat16* out, int tokens, bool full_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int tid = threadIdx.x;
    const int row = blockIdx.x, col = tid, lane = tid & 31, warp = tid / 32;
    const uint4 w_vec = load_bf16_vector(weight + col * 8);
    __shared__ int row_idx[kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        if (row < tokens && tid < kTopK) {
            row_idx[tid] = p.expanded_idx[row * p.top_k + tid];
            row_scores[tid] = p.scores[row * p.top_k + tid];
        }
        __syncthreads();
    }
    cudaGridDependencySynchronize();
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    auto& ctr = ws.control().fin1;
    const uint32_t phase = load_phase(ctr);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const int slot = phase & 1;
    constexpr int vecs = 448, local_vecs = vecs / kPeers;
    const int begin = ws.rank * local_vecs;
    __shared__ float warp_ss[14];
    if constexpr (kTopK > 0) {
        expanded_idx = row_idx;
        scores = row_scores;
    } else {
        expanded_idx += row * p.top_k;
        scores += row * p.top_k;
    }
    uint4 v = finalize_vector<kTopK, 8>(gemm2_out, p.hidden, p.top_k, col, expanded_idx, scores);
    const size_t offset = ws.fin1.offset + slot * ws.fin1.slot_bytes +
        size_t((row * kPeers + ws.rank) * vecs + col) * sizeof(uint4);
    if constexpr (kUseMc) {
        push_vector<true>(ws.mc, ws.peers, ws.rank, offset, sanitize_vector(v));
    } else {
        push_remote_peers(ws.peers, ws.rank, offset, sanitize_vector(v));
    }
    if constexpr (kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();
    auto* local = ws.fin1.at<uint4>(ws.local, slot) + row * kPeers * vecs;
    if constexpr (kUseMc) {
        v = sum_peers<false>(local + col, vecs, ws.timeout_ns);
    } else {
        v = sum_peers_skip_self<false>(local + col, vecs, v, ws.rank, ws.timeout_ns);
    }
    float ss = squared_norm(v);
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, mask);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    float total = 0.f;
    #pragma unroll
    for (int c = 0; c < 7; ++c) {
        const float partial = warp_ss[2 * c] + warp_ss[2 * c + 1];
        total += partial;
    }
    const float inv_val = rsqrtf(total / p.hidden + eps);
    if (full_out || (begin <= col && col < begin + local_vecs)) {
        const size_t output_i = full_out ? size_t(row) * vecs + col
                                        : size_t(row) * local_vecs + col - begin;
        store_normalized(out + output_i * 8, v, inv_val, w_vec);
    }
    if constexpr (!kTriggerAfterPush) {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    #pragma unroll
    for (int peer = 0; peer < kPeers; ++peer) {
        if constexpr (kUseMc) {
            refill(local + col + peer * vecs, kBfEmpty);
        } else if (peer != ws.rank) {
            refill(local + col + peer * vecs, kBfEmpty);
        }
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

template <int kTopK, bool kTriggerAfterPush, bool kUseMc>
__global__ __launch_bounds__(448, 1)
void moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps, __nv_bfloat16* out, int tokens, bool full_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x;
    const int r1 = blockIdx.x + gridDim.x;
    const bool has_r1 = r1 < tokens;
    const int col = tid, lane = tid & 31, warp = tid / 32;
    __shared__ int row_idx[2][kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[2][kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        if (r0 < tokens && tid < kTopK) {
            row_idx[0][tid] = p.expanded_idx[r0 * p.top_k + tid];
            row_scores[0][tid] = p.scores[r0 * p.top_k + tid];
        }
        if (has_r1 && tid < kTopK) {
            row_idx[1][tid] = p.expanded_idx[r1 * p.top_k + tid];
            row_scores[1][tid] = p.scores[r1 * p.top_k + tid];
        }
        __syncthreads();
    }
    cudaGridDependencySynchronize();
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    auto& ctr = ws.control().fin1;
    const uint32_t phase = load_phase(ctr);
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const int slot = phase & 1;
    constexpr int vecs = 448, local_vecs = vecs / kPeers;
    const int begin = ws.rank * local_vecs;
    __shared__ float warp_ss[14];

    // Push both rows before polling either so row 1's finalize overlaps row 0's NVLink RTT.
    const int* idx0 = (kTopK > 0) ? row_idx[0] : (expanded_idx + r0 * p.top_k);
    const float* sc0 = (kTopK > 0) ? row_scores[0] : (scores + r0 * p.top_k);
    uint4 v0 = finalize_vector<kTopK, 8>(gemm2_out, p.hidden, p.top_k, col, idx0, sc0);
    const size_t off0 = ws.fin1.offset + slot * ws.fin1.slot_bytes +
        size_t((r0 * kPeers + ws.rank) * vecs + col) * sizeof(uint4);
    if constexpr (kUseMc) {
        push_vector<true>(ws.mc, ws.peers, ws.rank, off0, sanitize_vector(v0));
    } else {
        push_remote_peers(ws.peers, ws.rank, off0, sanitize_vector(v0));
    }

    uint4 v1{};
    if (has_r1) {
        const int* idx1 = (kTopK > 0) ? row_idx[1] : (expanded_idx + r1 * p.top_k);
        const float* sc1 = (kTopK > 0) ? row_scores[1] : (scores + r1 * p.top_k);
        v1 = finalize_vector<kTopK, 8>(gemm2_out, p.hidden, p.top_k, col, idx1, sc1);
        const size_t off1 = ws.fin1.offset + slot * ws.fin1.slot_bytes +
            size_t((r1 * kPeers + ws.rank) * vecs + col) * sizeof(uint4);
        if constexpr (kUseMc) {
            push_vector<true>(ws.mc, ws.peers, ws.rank, off1, sanitize_vector(v1));
        } else {
            push_remote_peers(ws.peers, ws.rank, off1, sanitize_vector(v1));
        }
    }
    const uint4 w_vec = load_bf16_vector(weight + col * 8);
    if constexpr (kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();

    auto* local0 = ws.fin1.at<uint4>(ws.local, slot) + r0 * kPeers * vecs;
    if constexpr (kUseMc) {
        v0 = sum_peers<false>(local0 + col, vecs, ws.timeout_ns);
    } else {
        v0 = sum_peers_skip_self<false>(local0 + col, vecs, v0, ws.rank, ws.timeout_ns);
    }
    float ss0 = squared_norm(v0);
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, mask);
    if (lane == 0) warp_ss[warp] = ss0;
    __syncthreads();
    float total0 = 0.f;
    #pragma unroll
    for (int c = 0; c < 7; ++c) total0 += (warp_ss[2 * c] + warp_ss[2 * c + 1]);
    const float inv0 = rsqrtf(total0 / p.hidden + eps);
    if (full_out || (begin <= col && col < begin + local_vecs)) {
        const size_t output_i = full_out ? size_t(r0) * vecs + col
                                        : size_t(r0) * local_vecs + col - begin;
        store_normalized(out + output_i * 8, v0, inv0, w_vec);
    }

    auto* local1 = has_r1 ? (ws.fin1.at<uint4>(ws.local, slot) + r1 * kPeers * vecs) : nullptr;
    if (has_r1) {
        __syncthreads();
        if constexpr (kUseMc) {
            v1 = sum_peers<false>(local1 + col, vecs, ws.timeout_ns);
        } else {
            v1 = sum_peers_skip_self<false>(local1 + col, vecs, v1, ws.rank, ws.timeout_ns);
        }
        float ss1 = squared_norm(v1);
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1)
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, mask);
        if (lane == 0) warp_ss[warp] = ss1;
        __syncthreads();
        float total1 = 0.f;
        #pragma unroll
        for (int c = 0; c < 7; ++c) total1 += (warp_ss[2 * c] + warp_ss[2 * c + 1]);
        const float inv1 = rsqrtf(total1 / p.hidden + eps);
        if (full_out || (begin <= col && col < begin + local_vecs)) {
            const size_t output_i = full_out ? size_t(r1) * vecs + col
                                            : size_t(r1) * local_vecs + col - begin;
            store_normalized(out + output_i * 8, v1, inv1, w_vec);
        }
    }
    if constexpr (!kTriggerAfterPush) {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    #pragma unroll
    for (int peer = 0; peer < kPeers; ++peer) {
        if constexpr (kUseMc) {
            refill(local0 + col + peer * vecs, kBfEmpty);
        } else if (peer != ws.rank) {
            refill(local0 + col + peer * vecs, kBfEmpty);
        }
    }
    if (has_r1) {
        #pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
            if constexpr (kUseMc) {
                refill(local1 + col + peer * vecs, kBfEmpty);
            } else if (peer != ws.rank) {
                refill(local1 + col + peer * vecs, kBfEmpty);
            }
        }
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

template <int kTopK, int kCtaThreads, bool kTriggerAfterPush = false>
__global__ __launch_bounds__(kCtaThreads, 1) void moe_finalize_ar_rmsnorm_nvls_1shot(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps,
        __nv_bfloat16* out, int tokens, bool full_out, int splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto& ctr = ws.control().fin1;
    uint32_t phase = load_phase(ctr);
    cudaGridDependencySynchronize();
    phase = load_phase(ctr);  // Retire the preceding launch's finish_phase first.
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    const int slot = phase & 1;
    const int row = blockIdx.x / splits, s = blockIdx.x % splits;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int vecs = p.hidden / 8, local_vecs = vecs / kPeers;
    const int slice_begin = vecs * s / splits, slice_end = vecs * (s + 1) / splits;
    auto* mc = ws.fin1.at<uint4>(ws.mc, slot) + (row * kPeers + ws.rank) * vecs;
    auto* local = ws.fin1.at<uint4>(ws.local, slot) + row * kPeers * vecs;
    extern __shared__ uint4 extra_slices[];
    __shared__ float warp_ss[kCtaThreads / 32];
    __shared__ float inv;
    __shared__ int row_idx[kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        if (tid < kTopK) {
            row_idx[tid] = expanded_idx[row * p.top_k + tid];
            row_scores[tid] = scores[row * p.top_k + tid];
        }
        __syncthreads();
        expanded_idx = row_idx;
        scores = row_scores;
    } else {
        expanded_idx += row * p.top_k;
        scores += row * p.top_k;
    }
    for (int i = slice_begin + tid; i < slice_end; i += kCtaThreads) {
        uint4 v = finalize_vector<kTopK>(gemm2_out, p.hidden, p.top_k, i,
                expanded_idx, scores);
        multicast_store(mc + i, sanitize_vector(v));
    }
    if constexpr (kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();
    uint4 owned{};
    float ss = 0.f;
    for (int i = slice_begin + tid; i < slice_end; i += kCtaThreads) {
        uint4 v = sum_peers<true>(local + i, vecs, ws.timeout_ns);
        ss += squared_norm(v);
        // Keep the last vector per thread in registers; only earlier vectors
        // need shared storage when the row is wider than the CTA.
        if (i + kCtaThreads < slice_end) extra_slices[i - slice_begin] = v;
        else owned = v;
    }
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, mask);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        #pragma unroll
        for (int w = 0; w < kCtaThreads / 32; ++w) total += warp_ss[w];
        if (splits > 1) publish_fin_partial(&ws.control().fin1_part_ss[row][s], phase, total);
        else inv = rsqrtf(total / p.hidden + eps);
    }
    {
        __shared__ float part_ss[kMaxRowSplits];
        if (splits > 1) {
            if (tid < splits)
                part_ss[tid] = wait_fin_partial(&ws.control().fin1_part_ss[row][tid], phase, ws.timeout_ns);
            __syncthreads();
            if (tid == 0) {
                float total = 0.f;
                for (int split = 0; split < splits; ++split) total += part_ss[split];
                inv = rsqrtf(total / p.hidden + eps);
            }
        }
    }
    __syncthreads();
    const int begin = ws.rank * local_vecs;
    for (int i = slice_begin + tid; i < slice_end; i += kCtaThreads) {
        if (full_out || (begin <= i && i < begin + local_vecs)) {
            uint4 v = i + kCtaThreads < slice_end ? extra_slices[i - slice_begin] : owned;
            const size_t output_i = full_out ? size_t(row) * vecs + i : size_t(row) * local_vecs + (i - begin);
            store_normalized(out + output_i * 8, v, inv, weight + i * 8);
        }
    }
    __syncthreads();
    if constexpr (!kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

template <int kTopK>
__global__ __launch_bounds__(kFin2ShotThreads) void moe_finalize_ar_rmsnorm_nvls_2shot(
        const __grid_constant__ NvlsWorkspace ws, const __grid_constant__ Params p,
        const __nv_bfloat16* weight, float eps,
        __nv_bfloat16* out, int tokens, bool full_out) {
    const int tid = threadIdx.x;
    __shared__ int row_idx[kTopK > 0 ? kTopK : 1];
    __shared__ float row_scores[kTopK > 0 ? kTopK : 1];
    if constexpr (kTopK > 0) {
        // Routing is ready before the preceding GEMM's dependency release.
        if (blockIdx.x < tokens && tid < kTopK) {
            row_idx[tid] = p.expanded_idx[blockIdx.x * p.top_k + tid];
            row_scores[tid] = p.scores[blockIdx.x * p.top_k + tid];
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const int* expanded_idx = pdl_acquire_ptr(p.expanded_idx);
    const float* scores = pdl_acquire_ptr(p.scores);
    const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);
    weight = pdl_acquire_ptr(weight);
    auto& ctrl = ws.control();
    const uint32_t phase = load_phase(ctrl.fin2);
    const int slot = phase & 1;
    const int lane = tid & 31, warp = tid / 32;
    const int vecs = p.hidden / 8, local_vecs = vecs / kPeers;
    const int begin = ws.rank * local_vecs;
    __shared__ float warp_ss[kFin2ShotThreads / 32];
    __shared__ float inv;
    extern __shared__ uint4 extra_slices[];
    auto* extra_weights = extra_slices + max(0, local_vecs - kFin2ShotThreads);
    // Every peer publishes its row partial only after debiting fin_ready.
    // Consuming all partials therefore precedes the next row's credit on
    // every rank; no credit can satisfy an earlier row's outstanding debit.
    for (int row = blockIdx.x; row < tokens; row += gridDim.x) {
        auto* dst = ws.rs.at<uint4>(ws.local, slot) + row * vecs;
        const int* rows = expanded_idx + row * p.top_k;
        const float* weights = scores + row * p.top_k;
        if constexpr (kTopK > 0) {
            if (row != blockIdx.x) {
                __syncthreads();
                if (tid < kTopK) {
                    row_idx[tid] = rows[tid];
                    row_scores[tid] = weights[tid];
                }
                __syncthreads();
            }
            rows = row_idx;
            weights = row_scores;
        }
        for (int i = tid; i < vecs; i += kFin2ShotThreads)
            dst[i] = finalize_vector<kTopK, 8>(gemm2_out, p.hidden, p.top_k, i, rows, weights);
        mc_barrier_rel_acq(ws, ws.semaphores().fin_ready[slot][blockIdx.x]);

        uint4 owned{}, owned_weight{};
        float ss = 0.f;
        auto* src = ws.rs.at<uint4>(ws.mc, slot) + row * vecs + begin;
        for (int l = tid; l < local_vecs; l += kFin2ShotThreads) {
            const uint4 w_vec = load_bf16_vector(weight + (begin + l) * 8);
            if (l + kFin2ShotThreads < local_vecs) extra_weights[l] = w_vec;
            else owned_weight = w_vec;
            uint4 v = multicast_sum(src + l);
            ss += squared_norm(v);
            if (l + kFin2ShotThreads < local_vecs) extra_slices[l] = v;
            else owned = v;
        }
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1)
            ss += __shfl_xor_sync(0xffffffff, ss, mask);
        if (lane == 0) warp_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float total = 0.f;
            #pragma unroll
            for (int w = 0; w < kFin2ShotThreads / 32; ++w) total += warp_ss[w];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            auto* partial = ws.ss.at<float>(ws.mc, slot) + row * kPeers + ws.rank;
            asm volatile("multimem.st.weak.global.f32 [%0], %1;"
                         :: "l"(partial), "f"(total == 0.f ? 0.f : total) : "memory");
#else
            __trap();
#endif
        }
        if (tid < kPeers) {
            float total = wait_partial(ws.ss.at<float>(ws.local, slot) + row * kPeers + tid, ws.timeout_ns);
            #pragma unroll
            for (int mask = kPeers / 2; mask; mask >>= 1)
                total += __shfl_xor_sync(0xff, total, mask, kPeers);
            if (tid == 0) inv = rsqrtf(total / p.hidden + eps);
        }
        __syncthreads();
        for (int l = tid; l < local_vecs; l += kFin2ShotThreads) {
            uint4 v = l + kFin2ShotThreads < local_vecs ? extra_slices[l] : owned;
            const uint4 w_vec = l + kFin2ShotThreads < local_vecs ? extra_weights[l] : owned_weight;
            if (full_out) {
                v = normalized_vector(v, inv, w_vec);
                multicast_store(ws.fin_full.at<uint4>(ws.mc, slot) + size_t(row) * vecs + begin + l,
                                sanitize_vector(v));
            } else {
                store_normalized(out + (row * local_vecs + l) * 8, v, inv, w_vec);
            }
        }
        __syncthreads();  // Finish readers before reusing inv and extra_slices.
    }
    if (full_out) {
        for (size_t idx = size_t(blockIdx.x) * kFin2ShotThreads + tid;
             idx < size_t(tokens) * vecs; idx += size_t(gridDim.x) * kFin2ShotThreads) {
            uint4 v = wait_bf16_vector<false>(ws.fin_full.at<uint4>(ws.local, slot) + idx, ws.timeout_ns);
            store_bf16_vector(out + idx * 8, v);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (full_out) {
        for (size_t idx = size_t(blockIdx.x) * kFin2ShotThreads + tid;
             idx < size_t(tokens) * vecs; idx += size_t(gridDim.x) * kFin2ShotThreads)
            refill(ws.fin_full.at<uint4>(ws.local, slot) + idx, kBfEmpty);
    }
    finish_phase(ctrl.fin2, phase);
}

struct ArSubchunk {
    int begin, end;
    __device__ ArSubchunk(int vecs, int peer) {
        const int first = vecs * peer / kPeers;
        const int count = vecs * (peer + 1) / kPeers - first;
        begin = first + count * blockIdx.x / gridDim.x;
        end = first + count * (blockIdx.x + 1) / gridDim.x;
    }
};

template <class Operation>
__device__ __forceinline__ void visit_ar_subchunk(int vecs, int peer, Operation op) {
    const ArSubchunk chunk(vecs, peer);
    for (int base = chunk.begin + threadIdx.x; base < chunk.end; base += 4 * blockDim.x) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j * blockDim.x;
            if (i < chunk.end) op(i);
        }
    }
}

template <bool two_shot, int kThreads = two_shot ? kArThreads : kPeerThreads,
          bool kUseMc = true, bool kEarlyPdl = false>
__global__ __launch_bounds__(kThreads, 1) void nvls_allreduce_bf16(
        const __grid_constant__ NvlsWorkspace ws, const __nv_bfloat16* x, __nv_bfloat16* out, int vecs,
        bool signal_shared_done = false) {
    static_assert(!two_shot || !kEarlyPdl, "early PDL requires the one-shot protocol");
    auto& ctrl = ws.control();
    auto& ctr = two_shot ? ctrl.ar2 : ctrl.ar1;
    uint32_t phase = load_phase(ctr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    phase = load_phase(ctr);
#endif
    x = pdl_acquire_ptr(x);
    const int slot = phase & 1;
    if constexpr (two_shot) {
        auto* in = ws.ar_in.at<uint4>(ws.local, slot);
        auto* mc_in = ws.ar_in.at<uint4>(ws.mc, slot);
        auto* mc_out = ws.ar_out.at<uint4>(ws.mc, slot);
        auto* local = ws.ar_out.at<uint4>(ws.local, slot);
        for (int peer = 0; peer < kPeers; ++peer)
            visit_ar_subchunk(vecs, peer, [&](int i) { in[i] = load_bf16_vector(x + i * 8); });
        mc_barrier_rel_acq(ws, ws.semaphores().ar_ready[blockIdx.x]);
        visit_ar_subchunk(vecs, ws.rank, [&](int i) { multicast_store(mc_out + i, multicast_sum(mc_in + i)); });
        mc_barrier_rel_acq(ws, ws.semaphores().ar_done[blockIdx.x]);
        for (int peer = 0; peer < kPeers; ++peer)
            visit_ar_subchunk(vecs, peer, [&](int i) {
                store_bf16_vector(out + i * 8,
                    load_bf16_vector(reinterpret_cast<const __nv_bfloat16*>(local + i)));
            });
    } else {
        const int global_tid = kThreads == kArOneShotThreads
            ? (blockIdx.x + gridDim.x * (threadIdx.x >> 5)) * 32 + (threadIdx.x & 31)
            : blockIdx.x * blockDim.x + threadIdx.x;
        // An empty tensor still participates, so that it orders slot reuse.
        const int count = max(vecs, 1);
        const size_t offset = ws.ar1.offset + slot * ws.ar1.slot_bytes +
            size_t(ws.rank) * count * sizeof(uint4);
        auto* local = ws.ar1.at<uint4>(ws.local, slot);
        for (int i = global_tid; i < count; i += gridDim.x * blockDim.x) {
            uint4 v = vecs ? load_bf16_vector(x + i * 8) : make_uint4(0, 0, 0, 0);
            if constexpr (kUseMc) {
                push_vector<true>(ws.mc, ws.peers, ws.rank, offset + i * sizeof(uint4), sanitize_vector(v));
            } else {
                push_remote_peers(ws.peers, ws.rank, offset + i * sizeof(uint4), sanitize_vector(v));
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if constexpr (kEarlyPdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
        for (int i = global_tid; i < count; i += gridDim.x * blockDim.x) {
            uint4 v;
            if constexpr (kUseMc) {
                v = sum_peers<true>(local + i, count, ws.timeout_ns);
            } else {
                const uint4 self_v = vecs ? sanitize_vector(load_bf16_vector(x + i * 8)) : make_uint4(0, 0, 0, 0);
                v = sum_peers_skip_self<true>(local + i, count, self_v, ws.rank, ws.timeout_ns);
            }
            if (vecs) store_bf16_vector(out + i * 8, v);
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (!kEarlyPdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
    finish_phase(ctr, phase, signal_shared_done ? &ctrl.shared_ar_seq : nullptr);
}

// Each warp produces one column, so a CTA publishes eight BF16 outputs across
// up to kUpProjTileM rows per weight pass. A bounded activation tile admits
// every positive K divisible by 64 while reading the weight matrix once per
// eight rows. All producers run before peer polling.
constexpr int kUpProjTileM = 8;
constexpr int kUpProjTileK = 512;
__global__ __launch_bounds__(kPeerThreads, 1) void up_proj_allgather_add_bf16(
        const __grid_constant__ GatherWorkspace ws, const __nv_bfloat16* x,
        const __nv_bfloat16* __restrict__ weight, const __nv_bfloat16* addend,
        __nv_bfloat16* out, int tokens, int cols, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto& ctr = ws.counter();
    uint32_t phase = load_phase(ctr);
    cudaGridDependencySynchronize();
    phase = load_phase(ctr);
    x = pdl_acquire_ptr(x);
    addend = pdl_acquire_ptr(addend);
    const int slot = phase & 1, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid / 32, vecs = cols / 8;
    const int row_tiles = (tokens + kUpProjTileM - 1) / kUpProjTileM;
    __shared__ __align__(16) __nv_bfloat16 stage[kUpProjTileM][kUpProjTileK];
    __shared__ __align__(16) __nv_bfloat16 result[kUpProjTileM][8];
    for (int idx = blockIdx.x; idx < row_tiles * vecs; idx += gridDim.x) {
        const int r0 = (idx / vecs) * kUpProjTileM;
        const int col = idx % vecs;
        const int rows = min(kUpProjTileM, tokens - r0);
        float acc[kUpProjTileM] = {};
        for (int base = 0; base < k; base += kUpProjTileK) {
            const int width = min(kUpProjTileK, k - base);
            const int vec_w = width / 8;
            for (int i = tid; i < rows * vec_w; i += kPeerThreads) {
                const int m = i / vec_w, v = i % vec_w;
                reinterpret_cast<uint4*>(stage[m])[v] =
                    *reinterpret_cast<const uint4*>(x + size_t(r0 + m) * k + base + v * 8);
            }
            __syncthreads();
            for (int i = lane * 8; i < width; i += 32 * 8) {
                const Float8 w = unpack_bf16_vector(*reinterpret_cast<const uint4*>(
                    weight + size_t(col * 8 + warp) * k + base + i));
                #pragma unroll
                for (int m = 0; m < kUpProjTileM; ++m) {
                    if (m < rows) {
                        const Float8 a = unpack_bf16_vector(*reinterpret_cast<const uint4*>(stage[m] + i));
                        acc[m] = fmaf(a.v0.x, w.v0.x, acc[m]);
                        acc[m] = fmaf(a.v0.y, w.v0.y, acc[m]);
                        acc[m] = fmaf(a.v1.x, w.v1.x, acc[m]);
                        acc[m] = fmaf(a.v1.y, w.v1.y, acc[m]);
                        acc[m] = fmaf(a.v2.x, w.v2.x, acc[m]);
                        acc[m] = fmaf(a.v2.y, w.v2.y, acc[m]);
                        acc[m] = fmaf(a.v3.x, w.v3.x, acc[m]);
                        acc[m] = fmaf(a.v3.y, w.v3.y, acc[m]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int m = 0; m < kUpProjTileM; ++m) {
            if (m < rows) {
                float s = acc[m];
                #pragma unroll
                for (int offset = 16; offset; offset >>= 1)
                    s += __shfl_down_sync(0xffffffffu, s, offset);
                if (lane == 0) result[m][warp] = __float2bfloat16_rn(s);
            }
        }
        __syncthreads();
        if (tid < rows)
            multicast_store(ws.slice(ws.mc, slot, r0 + tid, ws.rank) + col,
                sanitize_vector(*reinterpret_cast<const uint4*>(result[tid])));
        __syncthreads();
    }
    const size_t recv_count = size_t(tokens) * kPeers * vecs;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + tid;
         idx < recv_count; idx += size_t(gridDim.x) * blockDim.x) {
        const size_t packet = idx / vecs;
        const int row = int(packet / kPeers), peer = int(packet % kPeers), col = int(idx % vecs);
        const uint4 value = wait_bf16_vector<true>(
            ws.slice(ws.peers[ws.rank], slot, row, peer) + col, ws.timeout_ns);
        const size_t offset = idx * 8;
        const uint4 extra = load_bf16_vector(addend + offset);
        store_bf16_vector(out + offset, pack_bf16_vector(
            add_vector(unpack_bf16_vector(value), unpack_bf16_vector(extra))));
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

constexpr int kUpGemvK = 3584;
constexpr int kUpGemvVecSize = 16;
constexpr int kUpGemvThreads = kUpGemvK / kUpGemvVecSize;

__device__ __forceinline__ float dot_bf16_vector(uint4 a, uint4 b, float acc) {
    const Float8 x = unpack_bf16_vector(a), w = unpack_bf16_vector(b);
    acc = fmaf(x.v0.x, w.v0.x, acc);
    acc = fmaf(x.v0.y, w.v0.y, acc);
    acc = fmaf(x.v1.x, w.v1.x, acc);
    acc = fmaf(x.v1.y, w.v1.y, acc);
    acc = fmaf(x.v2.x, w.v2.x, acc);
    acc = fmaf(x.v2.y, w.v2.y, acc);
    acc = fmaf(x.v3.x, w.v3.x, acc);
    return fmaf(x.v3.y, w.v3.y, acc);
}

// kM == 0 handles the remaining positive row counts without a register-indexed
// activation array. Only the receiver advances the shared gather phase.
template <int kM, int kNSplit, bool kUseMc>
__global__ __launch_bounds__(kUpGemvThreads, 1) void up_proj_gemv_push_bf16(
        const __grid_constant__ GatherWorkspace ws, const __nv_bfloat16* x,
        const __nv_bfloat16* weight, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert((kNSplit == 2 || kNSplit == 8) &&
                  (kM == 0 || kM == 1 || kM == 2 || kM == 4 || kM == 8));
    const int tx = threadIdx.x, bx = blockIdx.x, lane = tx & 31, warp = tx / 32;
    uint4 weight_vec[kNSplit][2];
    #pragma unroll
    for (int n = 0; n < kNSplit; ++n) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto* ptr = weight + (bx * kNSplit + n) * kUpGemvK + tx * kUpGemvVecSize + half * 8;
            // Volatile loads keep input-independent prefetches before the wait.
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(weight_vec[n][half].x), "=r"(weight_vec[n][half].y),
                           "=r"(weight_vec[n][half].z), "=r"(weight_vec[n][half].w)
                         : "l"(ptr) : "memory");
        }
    }
    cudaGridDependencySynchronize();
    const uint32_t phase = load_phase(ws.counter());
    x = pdl_acquire_ptr(x);
    const int slot = phase & 1, rows = kM ? kM : tokens;
    __shared__ float warp_sums[kM ? kM : 8][kNSplit][7];
    #pragma unroll 1
    for (int m = 0; m < rows; ++m) {
        const auto* ptr = x + m * kUpGemvK + tx * kUpGemvVecSize;
        const uint4 a0 = load_bf16_vector(ptr), a1 = load_bf16_vector(ptr + 8);
        #pragma unroll
        for (int n = 0; n < kNSplit; ++n) {
            float acc = dot_bf16_vector(a0, weight_vec[n][0], 0.f);
            acc = dot_bf16_vector(a1, weight_vec[n][1], acc);
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            if (lane == 0) warp_sums[m][n][warp] = acc;
        }
    }
    __syncthreads();
    if (tx < rows) {
        float sums[kNSplit] = {};
        #pragma unroll
        for (int n = 0; n < kNSplit; ++n) {
            #pragma unroll
            for (int w = 0; w < 7; ++w) sums[n] += warp_sums[tx][n][w];
        }
        if constexpr (kNSplit == 8) {
            const uint4 value = make_uint4(
                float2_to_bf16x2({sums[0], sums[1]}), float2_to_bf16x2({sums[2], sums[3]}),
                float2_to_bf16x2({sums[4], sums[5]}), float2_to_bf16x2({sums[6], sums[7]}));
            // slice() addresses uint4 packets: bx is exactly eight BF16 columns.
            const size_t offset = reinterpret_cast<uint8_t*>(
                ws.slice(ws.peers[ws.rank], slot, tx, ws.rank) + bx) - ws.peers[ws.rank];
            push_vector<kUseMc>(ws.mc, ws.peers, ws.rank, offset, sanitize_vector(value));
        } else {
            const unsigned pair = sanitize_pair(float2_to_bf16x2({sums[0], sums[1]}));
            if constexpr (kUseMc) {
                auto* dst = reinterpret_cast<uint32_t*>(ws.slice(ws.mc, slot, tx, ws.rank)) + bx;
                asm volatile("multimem.st.weak.global.f32 [%0], %1;"
                             :: "l"(dst), "f"(__uint_as_float(pair)) : "memory");
            } else {
                #pragma unroll
                for (int p = 0; p < kPeers; ++p) {
                    auto* dst = reinterpret_cast<uint32_t*>(
                        ws.slice(ws.peers[(ws.rank + p) & 7], slot, tx, ws.rank)) + bx;
                    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                                 :: "l"(dst), "r"(pair) : "memory");
                }
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
#else
    __trap();
#endif
}

// This consumer observes Lamport packets directly. It can run alongside the
// producer's remaining CTAs; waiting for its grid would defeat that overlap.
__global__ __launch_bounds__(kAgRecvThreads, 1) void allgather_add_bf16_recv(
        const __grid_constant__ GatherWorkspace ws, const __nv_bfloat16* addend,
        __nv_bfloat16* out, int tokens, int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto& ctr = ws.counter();
    const uint32_t phase = load_phase(ctr);
    cudaTriggerProgrammaticLaunchCompletion();
    const int slot = phase & 1, vecs = cols / 8;
    const size_t total_recv = size_t(tokens) * kPeers * vecs;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_recv; idx += size_t(gridDim.x) * blockDim.x) {
        const size_t packet = idx / vecs;
        const int row = int(packet / kPeers), peer = int(packet % kPeers), col = int(idx % vecs);
        const uint4 value = wait_bf16_vector<true>(
            ws.slice(ws.peers[ws.rank], slot, row, peer) + col, ws.timeout_ns);
        const size_t offset = idx * 8;
        const uint4 extra = load_bf16_vector(addend + offset);
        store_bf16_vector(out + offset, pack_bf16_vector(
            add_vector(unpack_bf16_vector(value), unpack_bf16_vector(extra))));
    }
    finish_phase(ctr, phase);
#else
    __trap();
#endif
}

// Alternate slots on consecutive calls. Passing the other slot's peer barrier
// proves all peers finished the previous pull before a producer reuses its slot.
// Producers and pulls must be ordered on the same stream on every rank.
template <int kThreads>
__global__ __launch_bounds__(kThreads, 1) void allgather_add_pull_bf16(
        const __grid_constant__ NvlsWorkspace ws, int slot,
        const __nv_bfloat16* addend, __nv_bfloat16* out, int tokens, int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    addend = pdl_acquire_ptr(addend);
    mc_barrier_rel_acq(ws, ws.semaphores().ag_pull_ready[slot][blockIdx.x]);
    const int vecs = cols / 8;
    const size_t recv_count = size_t(tokens) * kPeers * vecs;
    for (size_t idx = size_t(blockIdx.x) * kThreads + threadIdx.x;
         idx < recv_count; idx += size_t(gridDim.x) * kThreads) {
        const size_t packet = idx / vecs;
        const int row = int(packet / kPeers);
        const int peer = int(packet % kPeers);
        const int col = int(idx % vecs);
        const uint4 value = ws.ag_pull.at<uint4>(ws.peers[peer], slot)[size_t(row) * vecs + col];
        const size_t offset = (size_t(row) * kPeers + peer) * cols + col * 8;
        const uint4 extra = load_bf16_vector(addend + offset);
        store_bf16_vector(out + offset, pack_bf16_vector(
            add_vector(unpack_bf16_vector(value), unpack_bf16_vector(extra))));
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Send all rows before polling the flat set of peer vectors.
// A zero-row call exchanges one dummy packet so it still orders slot reuse.
template <int kThreads, bool kUseMc, bool kEarlyPdl = false>
__global__ __launch_bounds__(kThreads, 1) void allgather_add_bf16(
        const __grid_constant__ GatherWorkspace ws, const __nv_bfloat16* local_slice,
        const __nv_bfloat16* addend, __nv_bfloat16* out, int tokens, int cols,
        uint32_t* shared_ar_seq = nullptr, uint32_t* shared_ag_seq = nullptr) {
    auto& ctr = ws.counter();
    uint32_t phase = load_phase(ctr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    phase = load_phase(ctr);
#endif
    local_slice = pdl_acquire_ptr(local_slice);
    addend = pdl_acquire_ptr(addend);
    const int slot = phase & 1;
    const int rows = max(tokens, 1), vecs = tokens ? cols / 8 : 1;
    const size_t global_tid = kThreads == kAgThreads
        ? (size_t(blockIdx.x) + size_t(gridDim.x) * (threadIdx.x >> 5)) * 32 + (threadIdx.x & 31)
        : size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t send_count = size_t(rows) * vecs;
    const size_t rank_offset = reinterpret_cast<uint8_t*>(
        ws.dense_slice(ws.peers[ws.rank], slot, ws.rank, rows, vecs)) - ws.peers[ws.rank];
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = global_tid; idx < send_count; idx += stride) {
        uint4 v = tokens ? load_bf16_vector(local_slice + idx * 8) : make_uint4(0, 0, 0, 0);
        v = sanitize_vector(v);
        if constexpr (kUseMc) {
            push_vector<true>(ws.mc, ws.peers, ws.rank, rank_offset + idx * sizeof(uint4), v);
        } else {
            push_remote_peers(ws.peers, ws.rank, rank_offset + idx * sizeof(uint4), v);
        }
    }
    if (shared_ar_seq != nullptr) {
        if (threadIdx.x == 0) {
            uint32_t ag_seq;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(ag_seq) : "l"(shared_ag_seq) : "memory");
            const uint32_t target = ag_seq + 1u;
            const Epoch start = timer_ns();
            uint32_t done;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(done) : "l"(shared_ar_seq) : "memory");
                if (static_cast<int32_t>(done - target) >= 0) break;
                if (timer_ns() - start >= ws.timeout_ns) __trap();
            } while (true);
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kEarlyPdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
    const size_t recv_count = size_t(rows) * kPeers * vecs;
    for (size_t idx = global_tid; idx < recv_count; idx += stride) {
        const size_t packet = idx / vecs;
        const int row = int(packet / kPeers), peer = int(packet % kPeers), col = int(idx % vecs);
        const size_t offset = idx * 8;
        const uint4 extra = tokens ? load_bf16_vector(addend + offset) : make_uint4(0, 0, 0, 0);
        uint4 value;
        if constexpr (!kUseMc) {
            if (peer == ws.rank) {
                value = tokens
                    ? sanitize_vector(load_bf16_vector(local_slice + (size_t(row) * vecs + col) * 8))
                    : make_uint4(0, 0, 0, 0);
            } else {
                value = wait_bf16_vector<true>(
                    ws.dense_slice(ws.peers[ws.rank], slot, peer, rows, vecs) + size_t(row) * vecs + col,
                    ws.timeout_ns);
            }
        } else {
            value = wait_bf16_vector<true>(
                ws.dense_slice(ws.peers[ws.rank], slot, peer, rows, vecs) + size_t(row) * vecs + col,
                ws.timeout_ns);
        }
        if (tokens) {
            const Float8 sum = add_vector(unpack_bf16_vector(value), unpack_bf16_vector(extra));
            store_bf16_vector(out + offset, pack_bf16_vector(sum));
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (!kEarlyPdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
    finish_phase(ctr, phase, shared_ag_seq);
}

}  // namespace
}  // namespace mxfp4_decode
