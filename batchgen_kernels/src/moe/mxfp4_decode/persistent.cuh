// Persistent mixed-input MoE over the resident, shuffled expert matrices.
#pragma once

#include "pdl.cuh"
#include "tensor_core.cuh"
#include <cub/block/block_scan.cuh>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace mxfp4_decode {

constexpr int kThreads = 256;
constexpr int kRouteThreads = 1024;
constexpr int kRouteMidThreads = 512;
constexpr int kRouteSmallThreads = 256;
constexpr int kRouteWarpScanThreads = 128;
struct RouteWarpScanStorage {
    uint32_t warp_totals[4];
};
struct RouteMidScanStorage {
    uint32_t warp_totals[16];
};
struct RouteBlockScanStorage {
    uint32_t warp_totals[32];
};
constexpr int kInfoDepth = 4;
constexpr int kSmem = 227 * 1024;
constexpr int kRouteSmem = 96 * 1024;

__host__ __device__ constexpr int route_stride_e(int local) {
    return local < 32 ? 32 : local;
}

__host__ __device__ constexpr size_t route_table_bytes(int words, int local) {
    return (words + 1) * route_stride_e(local) * sizeof(unsigned);
}

struct alignas(8) VInfo {
    uint16_t expert;
    uint16_t row_base;
    uint8_t count;
    uint8_t chunk;
    uint16_t pad;
};

struct Params {
    int hidden, inter, local, start, top_k, routes, capacity_v;
    int *group_count, *claim1, *claim2, *fc1_done;
    VInfo* vinfo;
    unsigned* token_bits;
    int* expanded_idx;
    const int* ids;
    const float* scores;
    const uint8_t *xs, *s1, *s2;
    uint8_t *act, *act_sf;
    __nv_bfloat16* gemm2_out;
};

struct GateRouteInputs {
    const __nv_bfloat16* logits;
    const float* bias;
    const int* valid;
    int* indices;
    float* weights;
    float scale;
    int experts;
    int64_t row_stride;
};

// Preserve the bitwise score ordering, including NaNs and expert-ID ties,
// used by w4c_pack_key in routing/gate_sigmoid_topk.cu.
__device__ __forceinline__ uint32_t gate_route_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t gate_route_pack_key(float v, int id) {
    uint32_t inv_id = (id >= 0) ? (0xffffffffu - static_cast<uint32_t>(id)) : 0u;
    return (static_cast<uint64_t>(gate_route_float_to_ordered_u32(v)) << 32) | static_cast<uint64_t>(inv_id);
}

__device__ __forceinline__ int gate_route_unpack_id(uint64_t key) {
    uint32_t inv_id = static_cast<uint32_t>(key & 0xffffffffull);
    return (inv_id == 0u) ? -1 : static_cast<int>(0xffffffffu - inv_id);
}

__device__ __forceinline__ uint64_t gate_route_warp_bitonic_sort32_desc(uint64_t val, int lane) {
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

__device__ __forceinline__ uint64_t gate_route_warp_merge_top16_desc(uint64_t v_desc_lo16_hi16, int lane) {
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

// The reference routing extension uses --use_fast_math; this translation
// unit deliberately does not. Match its FP32 exp/reciprocal and FTZ arithmetic
// locally without changing the persistent GEMMs' compilation policy.
__device__ __forceinline__ float gate_route_add(float a, float b) {
    float out;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float gate_route_mul(float a, float b) {
    float out;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float gate_route_reciprocal(float value) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(value));
    return out;
}

__device__ __forceinline__ float gate_route_sigmoid(float logit) {
    return gate_route_reciprocal(gate_route_add(1.0f, __expf(-logit)));
}

__device__ __forceinline__ void gate_route_mark(
    const Params& p, const GateRouteInputs& gate, unsigned* masks, int stride_e, uint16_t* ids) {
    const auto* logits = pdl_acquire_ptr(gate.logits);
    const float* bias = pdl_acquire_ptr(gate.bias);
    const int* valid = pdl_acquire_ptr(gate.valid);
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    for (int token = warp_id; token < p.routes / 16; token += num_warps) {
        const int r = token * 16 + lane;
        if (valid != nullptr && token >= *valid) {
            if (lane < 16) {
                gate.indices[r] = -1;
                gate.weights[r] = 0.0f;
                ids[r] = 0xffffu;
            }
            continue;
        }
        const auto* row_ptr = logits + int64_t(token) * gate.row_stride;
        uint64_t top16 = 0ull;
        for (int chunk = 0; chunk < gate.experts; chunk += 32) {
            const int e = chunk + lane;
            uint64_t key = 0ull;
            if (e < gate.experts) {
                const float logit = __bfloat162float(row_ptr[e]);
                const float raw = gate_route_sigmoid(logit);
                key = gate_route_pack_key(gate_route_add(raw, bias[e]), e);
            }
            key = gate_route_warp_bitonic_sort32_desc(key, lane);
            const uint64_t hi = __shfl_xor_sync(0xffffffffu, key, 16);
            top16 = gate_route_warp_merge_top16_desc(lane < 16 ? top16 : hi, lane);
        }
        const int my_idx = lane < 16 ? gate_route_unpack_id(top16) : -1;
        float my_raw = 0.0f;
        if (lane < 16) {
            const float logit = __bfloat162float(row_ptr[my_idx]);
            my_raw = gate_route_sigmoid(logit);
        }
        float sum_w = my_raw;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            sum_w = gate_route_add(sum_w, __shfl_xor_sync(0xffffffffu, sum_w, offset));
        const float inv_sum = gate_route_reciprocal(gate_route_add(sum_w, 1e-20f));
        if (lane < 16) {
            gate.indices[r] = my_idx;
            gate.weights[r] = gate_route_mul(gate_route_mul(my_raw, inv_sum), gate.scale);
            // Keep the expansion input on-chip across the shared prefix scan.
            ids[r] = static_cast<uint16_t>(my_idx);
            const unsigned e = unsigned(my_idx) - p.start;
            if (e < unsigned(p.local))
                atomicOr(&masks[(token / 32) * stride_e + e], 1u << (token % 32));
        }
    }
}

// Each register caches a token and its local expert, or an invalid route.
struct RouteQuad {
    uint32_t entries[4];
};

__device__ __forceinline__ RouteQuad load_route_quad(const Params& p, const int* ids, int r) {
    unsigned raw[4];
    if (r + 4 <= p.routes && (reinterpret_cast<uintptr_t>(ids) & 15) == 0) {
        const uint4 v = reinterpret_cast<const uint4*>(ids)[r / 4];
        raw[0] = v.x;
        raw[1] = v.y;
        raw[2] = v.z;
        raw[3] = v.w;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            raw[j] = r + j < p.routes ? unsigned(ids[r + j]) : ~0u;
    }

    RouteQuad quad;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned e = raw[j] - unsigned(p.start);
        const bool valid = r + j < p.routes && e < unsigned(p.local);
        const unsigned tok = (r + j) / p.top_k;
        quad.entries[j] = valid ? (tok << 16) | e : ~0u;
    }
    return quad;
}

__device__ __forceinline__ void mark_route_quad(
        const RouteQuad& quad, unsigned* s_bits, int stride_e, int lane) {
    (void)lane;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned entry = quad.entries[j], tok = entry >> 16, e = entry & 0xffffu;
        if (entry != ~0u) {
            atomicOr(&s_bits[(tok >> 5) * stride_e + e], 1u << (tok & 31));
        }
    }
}

template <int N, int kWords, bool kGate, int kThreads = kRouteThreads>
__device__ __forceinline__ void route_impl(const Params& p, const GateRouteInputs& gate) {
    int t = threadIdx.x;
    if (blockIdx.x == 1) {
        // The preceding MoE scheduler finishes counter accesses before its
        // PDL trigger. Its remaining FC2 epilogues only write projected rows.
        // Reset independent scratch while the routing inputs are still pending.
        int active = min(p.local, p.routes);
        int max_v = active + (p.routes - active) / N;
        // fc1_done starts at state[3]; peel it to align the uint4 stores.
        if (!t && max_v) p.fc1_done[0] = 0;
        const int vectors = max(0, max_v - 1) / 4;
        for (int v = t; v < vectors; v += kThreads)
            reinterpret_cast<uint4*>(p.fc1_done + 1)[v] = make_uint4(0, 0, 0, 0);
        for (int v = 1 + vectors * 4 + t; v < max_v; v += kThreads)
            p.fc1_done[v] = 0;
        if (!t) *p.claim1 = *p.claim2 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    } else {
        extern __shared__ __align__(16) unsigned dynamic_masks[];
        __shared__ __align__(16) unsigned small_masks[kWords == 1 ? 2048 : 1];
        unsigned* masks;
        if constexpr (kWords == 1) {
            static_assert(!kGate && (kThreads == kRouteSmallThreads || kThreads == kRouteMidThreads ||
                                    kThreads == kRouteThreads || kThreads == kRouteWarpScanThreads));
            masks = small_masks;
        } else {
            masks = dynamic_masks;
        }
        const int stride_e = route_stride_e(p.local);
        const int words = kWords * stride_e;
        auto* row_base_e = masks + words;
        auto* gate_ids = reinterpret_cast<uint16_t*>(row_base_e + stride_e);
        constexpr int kMaxLocal = kWords == 1 ? 1024 : kRouteSmem / ((kWords + 1) * sizeof(unsigned));
        constexpr int kPrefixEntries = kWords * kMaxLocal;
        __shared__ uint16_t s_row[kPrefixEntries];
        using Scan = cub::BlockScan<uint32_t, kThreads, cub::BLOCK_SCAN_WARP_SCANS>;
        using ScanStorage = std::conditional_t<kThreads == kRouteThreads,
            RouteBlockScanStorage, std::conditional_t<kThreads == kRouteMidThreads,
                RouteMidScanStorage, std::conditional_t<kThreads == kRouteWarpScanThreads,
                    RouteWarpScanStorage, typename Scan::TempStorage>>>;
        __shared__ ScanStorage scratch;
        __shared__ uint32_t warp_total;
        constexpr size_t kStaticBytes = sizeof(small_masks) + sizeof(s_row) + sizeof(scratch) + sizeof(warp_total);
        static_assert(kWords != 1 || sizeof(small_masks) >= route_table_bytes(1, kMaxLocal));
        static_assert(kStaticBytes <= 48 * 1024 && kStaticBytes + kRouteSmem <= kSmem);
        for (int i = t; i < words / 4; i += kThreads)
            reinterpret_cast<uint4*>(masks)[i] = make_uint4(0, 0, 0, 0);
        for (int i = (words / 4) * 4 + t; i < words; i += kThreads)
            masks[i] = 0;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
        // Keep Params immutable to avoid a per-thread local-memory copy.
        const int* ids = nullptr;
        const int first = 4 * t;
        RouteQuad first_quad;
        if constexpr (kGate) {
            gate_route_mark(p, gate, masks, stride_e, gate_ids);
        } else {
            ids = pdl_acquire_ptr(p.ids);
            if (first < p.routes) {
                first_quad = load_route_quad(p, ids, first);
                mark_route_quad(first_quad, masks, stride_e, t & 31);
            }
            for (int r = first + 4 * kThreads; r < p.routes; r += 4 * kThreads)
                mark_route_quad(load_route_quad(p, ids, r), masks, stride_e, t & 31);
        }
        __syncthreads();
        int groups = 0, rows = 0;
        for (int base = 0; base < p.local; base += kThreads) {
            int e = base + t, count = 0;
            uint32_t bits[kWords];
            if (e < p.local) {
                #pragma unroll
                for (int w = 0; w < kWords; ++w) {
                    bits[w] = masks[w * stride_e + e];
                    count += __popc(bits[w]);
                }
            }
            const int chunks = (count + N - 1) / N;
            // Both CTA totals are bounded by the plan's 16-bit route count.
            const uint32_t packed = uint32_t(chunks) | (uint32_t(count) << 16);
            uint32_t prefix = 0, total = 0;
            if constexpr (kThreads == kRouteWarpScanThreads) {
                // Host dispatch enforces p.local <= 128: this loop runs once,
                // so warp_totals cannot be overwritten by a later iteration.
                const int lane = t & 31, warp = t / 32;
                uint32_t sum = packed;
                #pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, sum, offset);
                    if (lane >= offset) sum += prev;
                }
                prefix = sum - packed;
                if (lane == 31) scratch.warp_totals[warp] = sum;
                __syncthreads();
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t warp_sum = scratch.warp_totals[w];
                    if (w < warp) prefix += warp_sum;
                    total += warp_sum;
                }
            } else if constexpr (kThreads == kRouteMidThreads) {
                // Host dispatch enforces p.local <= 512: single pass over 16 warps.
                const int lane = t & 31, warp = t / 32;
                uint32_t sum = packed;
                #pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, sum, offset);
                    if (lane >= offset) sum += prev;
                }
                prefix = sum - packed;
                if (lane == 31) scratch.warp_totals[warp] = sum;
                __syncthreads();
                const uint32_t w_val = lane < 16 ? scratch.warp_totals[lane] : 0u;
                uint32_t w_sum = w_val;
                #pragma unroll
                for (int offset = 1; offset < 16; offset *= 2) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, w_sum, offset);
                    if (lane >= offset) w_sum += prev;
                }
                const uint32_t w_excl = w_sum - w_val;
                prefix += __shfl_sync(0xffffffffu, w_excl, warp);
                total = __shfl_sync(0xffffffffu, w_sum, 15);
            } else if constexpr (kThreads == kRouteThreads) {
                const int lane = t & 31, warp = t / 32;
                uint32_t sum = packed;
                #pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, sum, offset);
                    if (lane >= offset) sum += prev;
                }
                prefix = sum - packed;
                if (lane == 31) scratch.warp_totals[warp] = sum;
                __syncthreads();
                const uint32_t w_val = scratch.warp_totals[lane];
                uint32_t w_sum = w_val;
                #pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, w_sum, offset);
                    if (lane >= offset) w_sum += prev;
                }
                const uint32_t w_excl = w_sum - w_val;
                prefix += __shfl_sync(0xffffffffu, w_excl, warp);
                total = __shfl_sync(0xffffffffu, w_sum, 31);
            } else if (p.local <= 32) {
                if (t < 32) {
                    uint32_t sum = packed;
#pragma unroll
                    for (int offset = 1; offset < 32; offset *= 2) {
                        uint32_t prev = __shfl_up_sync(0xffffffffu, sum, offset);
                        if (t >= offset) sum += prev;
                    }
                    prefix = sum - packed;
                    if (t == 31) warp_total = sum;
                }
                __syncthreads();
                total = warp_total;
            } else {
                Scan(scratch).ExclusiveSum(packed, prefix, total);
                __syncthreads();
            }
            int v0 = int(prefix & 0xffffu), ng = int(total & 0xffffu);
            int row0 = int(prefix >> 16), nr = int(total >> 16);
            if (e < p.local && chunks > 0) {
                int rb = rows + row0;
                row_base_e[e] = unsigned(rb);
                int offset = 0;
                #pragma unroll
                for (int w = 0; w < kWords; ++w) {
                    s_row[w * stride_e + e] = static_cast<uint16_t>(offset);
                    offset += __popc(bits[w]);
                }
                for (int c = 0; c < chunks; ++c) {
                    int v = groups + v0 + c;
                    p.vinfo[v] = {static_cast<uint16_t>(e),
                                  static_cast<uint16_t>(rb + c * N),
                                  static_cast<uint8_t>(min(N, count - c * N)),
                                  static_cast<uint8_t>(c), 0};
                    if constexpr (kWords == 1) {
                        reinterpret_cast<uint2*>(p.token_bits)[v] = make_uint2(bits[0], 0u);
                    } else if constexpr (kWords == 2) {
                        reinterpret_cast<uint2*>(p.token_bits)[v] = make_uint2(bits[0], bits[1]);
                    } else if constexpr (kWords % 4 == 0) {
                        #pragma unroll
                        for (int w = 0; w < kWords; w += 4)
                            reinterpret_cast<uint4*>(p.token_bits + v * kWords)[w / 4] =
                                make_uint4(bits[w], bits[w + 1], bits[w + 2], bits[w + 3]);
                    } else {
                        #pragma unroll
                        for (int w = 0; w < kWords; ++w)
                            p.token_bits[v * kWords + w] = bits[w];
                    }
                }
            }
            groups += ng;
            rows += nr;
            if constexpr (kThreads == kRouteThreads) {
                // Retire all readers before reusing warp totals in another chunk.
                if (base + kThreads < p.local) __syncthreads();
            }
        }
        if (!t) *p.group_count = groups;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        auto expanded_row = [&](unsigned e, unsigned tok) {
            if (e >= unsigned(p.local)) return -1;
            const int word = (tok >> 5) * stride_e + e;
            const unsigned lower = (1u << (tok & 31)) - 1u;
            return int(row_base_e[e]) + int(s_row[word]) + __popc(masks[word] & lower);
        };
        if constexpr (kGate) {
            for (int r = t; r < p.routes; r += kThreads)
                p.expanded_idx[r] = expanded_row(unsigned(gate_ids[r]) - p.start, r / p.top_k);
        } else {
            auto expand_quad = [&](int r, const RouteQuad& quad) {
                int rows4[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    rows4[j] = expanded_row(quad.entries[j] & 0xffffu, quad.entries[j] >> 16);
                if (r + 4 <= p.routes && (reinterpret_cast<uintptr_t>(p.expanded_idx) & 15) == 0) {
                    reinterpret_cast<uint4*>(p.expanded_idx)[r / 4] =
                        make_uint4(rows4[0], rows4[1], rows4[2], rows4[3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (r + j < p.routes) p.expanded_idx[r + j] = rows4[j];
                }
            };
            if (first < p.routes) expand_quad(first, first_quad);
            for (int r = first + 4 * kThreads; r < p.routes; r += 4 * kThreads)
                expand_quad(r, load_route_quad(p, ids, r));
        }
    }
}

template <int N, int kWords, int kThreads = kRouteThreads>
__global__ __launch_bounds__(kThreads, 1) void route_kernel(const __grid_constant__ Params p) {
    route_impl<N, kWords, false, kThreads>(p, GateRouteInputs{});
}

template <int N, int kWords>
__global__ __launch_bounds__(kRouteThreads, 1) void gate_route_kernel(
    const __grid_constant__ Params p, const __grid_constant__ GateRouteInputs gate) {
    route_impl<N, kWords, true>(p, gate);
}

template <int N>
struct Item {
    uint16_t tok[N];
    int v, tile, row, count, output_row;
    bool down;
};

template <int N>
struct alignas(1024) Stage {
    // The packed FP4 source occupies 8 KiB per box. TMA inserts padding
    // between 16-element groups for the mixed-input shared-memory format.
    uint8_t w[2][128 * 128], x[2][N * 128];
    uint8_t ws[2][512], xs[2][512];
};

template <int N>
struct Pipeline {
    static constexpr int stages = (N == 8) ? 6 : 5;
    Stage<N> stage[stages];
    float amax[4][N];
    uint64_t ready[stages], consumed[stages];
    uint64_t published[kInfoDepth], info_empty[kInfoDepth];
    uint64_t full[2], tmem_empty[2];
    Item<N> info[kInfoDepth];
    unsigned tmem;
    static constexpr int columns = 256;
    static_assert(4 * N + stages * 16 <= columns);
};

static_assert(sizeof(Pipeline<8>) <= kSmem && sizeof(Pipeline<16>) <= kSmem && sizeof(Pipeline<32>) <= kSmem);

__device__ inline void arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(shared_addr(bar)) : "memory");
}

__device__ inline void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(shared_addr(bar)) : "memory");
}

__device__ inline void wait_fc1(const int* count, int tiles) {
    int done;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(done) : "l"(count) : "memory");
    } while (done != tiles);
}

template <int kWords>
__device__ inline void load_token_words(const unsigned* base, int v, unsigned (&words)[kWords]) {
    if constexpr (kWords == 2) {
        uint2 w = reinterpret_cast<const uint2*>(base)[v];
        words[0] = w.x;
        words[1] = w.y;
    } else if constexpr (kWords % 4 == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(base + size_t(v) * kWords);
#pragma unroll
        for (int i = 0; i < kWords / 4; ++i) {
            uint4 w = src[i];
            words[4 * i + 0] = w.x;
            words[4 * i + 1] = w.y;
            words[4 * i + 2] = w.z;
            words[4 * i + 3] = w.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < kWords; ++i)
            words[i] = base[size_t(v) * kWords + i];
    }
}

template <int N, int kWords, int kHidden, int kInter>
__device__ void schedule(Pipeline<N>& pipe, Params p) {
    // All 32 lanes participate in FC1 to decode token bitmasks in parallel;
    // FC2 runs on a single elected lane and overlaps claim2 with wait_fc1.
    const int hidden = kHidden ? kHidden : p.hidden;
    const int inter = kInter ? kInter : p.inter;
    const int lane = threadIdx.x % 32;
    const int groups = *p.group_count;
    unsigned seq = 0;
    {
        const int tiles = inter / 64;
        const int total = groups * tiles;
        int claim_next = int(blockIdx.x);
        while (true) {
            const int task = __shfl_sync(0xffffffff, claim_next, 0);
            const int v = task / tiles;
            const int tile = task % tiles;
            const int v_safe = min(v, p.capacity_v - 1);
            // Issue VInfo + token_bits loads before the loop bound check.
            const VInfo vi = p.vinfo[v_safe];
            unsigned words[kWords];
            load_token_words<kWords>(p.token_bits, v_safe, words);
            if (task >= total) break;
            const unsigned slot = seq % kInfoDepth;
            if (seq >= kInfoDepth)
                wait_barrier(&pipe.info_empty[slot], ((seq / kInfoDepth) - 1) & 1);
            auto& inf = pipe.info[slot];
            const int n = vi.count;
            if (!lane) {
                inf.v = v;
                inf.tile = tile;
                inf.row = int(vi.expert) * (2 * inter) + tile * 128;
                inf.count = n;
                inf.output_row = int(vi.row_base);
                inf.down = false;
            }
            const int first = int(vi.chunk) * N;
            int seen = 0;
#pragma unroll
            for (int w = 0; w < kWords; ++w) {
                const unsigned mask = words[w];
                const int rank = seen + __popc(mask & ((1u << lane) - 1)) - first;
                if (((mask >> lane) & 1u) && unsigned(rank) < unsigned(n))
                    inf.tok[rank] = static_cast<uint16_t>(32 * w + lane);
                seen += __popc(mask);
            }
            __syncwarp();
            if (!lane) {
                arrive(&pipe.published[slot]);
                if (seq >= 1) {
                    // Gate FC1 prefetch to 2 items so early CTAs do not hoard work.
                    unsigned prev = seq - 1;
                    wait_barrier(&pipe.info_empty[prev % kInfoDepth], (prev / kInfoDepth) & 1);
                }
                claim_next = gridDim.x + atomicAdd(p.claim1, 1);
            }
            ++seq;
        }
    }
    if (elect_one_lane()) {
        const int tiles = (hidden / 128 + 1) / 2;
        const int total = groups * tiles;
        const int fc1_tiles = inter / 64;
        int claim_next = atomicAdd(p.claim2, 1);
        while (true) {
            const int task = claim_next;
            if (task >= total) break;
            // Overlap the next claim atomic with wait_fc1 and info publication.
            claim_next = atomicAdd(p.claim2, 1);
            int v = task / tiles, tile = task % tiles;
            int base = v & ~7;
            int size = min(8, groups - base);
            int offset = task - base * tiles;
            v = base + offset % size;
            tile = offset / size;
            const VInfo vi = p.vinfo[v];
            wait_fc1(p.fc1_done + v, fc1_tiles);
            const unsigned slot = seq % kInfoDepth;
            if (seq >= kInfoDepth)
                wait_barrier(&pipe.info_empty[slot], ((seq / kInfoDepth) - 1) & 1);
            auto& inf = pipe.info[slot];
            inf.v = v;
            inf.tile = tile;
            inf.row = int(vi.expert) * hidden + tile * 256;
            inf.count = vi.count;
            inf.output_row = int(vi.row_base);
            inf.down = true;
            arrive(&pipe.published[slot]);
            ++seq;
        }
        const unsigned slot = seq % kInfoDepth;
        if (seq >= kInfoDepth)
            wait_barrier(&pipe.info_empty[slot], ((seq / kInfoDepth) - 1) & 1);
        auto& inf = pipe.info[slot];
        inf.v = -1;
        inf.down = true;
        arrive(&pipe.published[slot]);
    }
}

__device__ inline void expect_tx(unsigned bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}

__device__ inline void weight_box(void* dst, const CUtensorMap* map, int k,
                                  int row, unsigned bar, uint64_t policy) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(shared_addr(dst)), "l"(map), "r"(k), "r"(row),
                    "r"(bar), "l"(policy) : "memory");
}

__device__ inline void weight_scales(void* dst, const void* src, int bytes,
                                    unsigned bar, uint64_t policy) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1], %2, [%3], %4;"
                 :: "r"(shared_addr(dst)), "l"(src), "r"(bytes), "r"(bar),
                    "l"(policy) : "memory");
}

template <bool Down, int N, int kHidden, int kInter>
__device__ inline void load_stage(Stage<N>& s, unsigned bar, const Item<N>& item,
                                  int item_row, int item_count, int item_output_row,
                                  Params p, int k, int boxes,
                                  const CUtensorMap* weights, const CUtensorMap* xmap,
                                  uint64_t policy, const CUtensorMap* act16 = nullptr, const CUtensorMap* act8 = nullptr) {
    const int hidden = kHidden ? kHidden : p.hidden;
    const int inter = kInter ? kInter : p.inter;
    int num_groups = (item_count + 3) / 4;
    const int down_n = (Down && item_count <= 8) ? 8 : ((Down && N == 32 && item_count <= 16) ? 16 : N);
    expect_tx(bar, boxes * (8192 + 512) + (Down ? down_n * 128 : boxes * num_groups * 4 * 128));
    // Issue high-latency HBM weight boxes and weight scales before L2-resident activations.
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        if (b >= boxes) break;
        int row = item_row + (Down ? b * 128 : 0);
        int col = k + (Down ? 0 : b * 128);
        weight_box(s.w[b], weights, col, row, bar, policy);
    }
    if constexpr (!Down) {
        const auto* sf = p.s1 + size_t(item_row) * (hidden / 32) + size_t(k / 128) * 512;
        weight_scales(s.ws, sf, boxes * 512, bar, policy);
        for (int g = 0; g < num_groups; ++g) {
            int r0 = item.tok[min(4 * g + 0, item_count - 1)];
            int r1 = item.tok[min(4 * g + 1, item_count - 1)];
            int r2 = item.tok[min(4 * g + 2, item_count - 1)];
            int r3 = item.tok[min(4 * g + 3, item_count - 1)];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if (b >= boxes) break;
                asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                             :: "r"(shared_addr(s.x[b] + g * 4 * 128)), "l"(xmap),
                                "r"(k + b * 128), "r"(r0), "r"(r1), "r"(r2),
                                "r"(r3), "r"(bar) : "memory");
            }
        }
    } else {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (b >= boxes) break;
            int row = item_row + b * 128;
            const auto* sf = p.s2 + size_t(row) * (inter / 32) + size_t(k / 128) * 512;
            weight_scales(s.ws[b], sf, 512, bar, policy);
        }
        const CUtensorMap* down_xmap = (item_count <= 8) ? act8 : ((N == 32 && item_count <= 16) ? act16 : xmap);
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :: "r"(shared_addr(s.x[0])), "l"(down_xmap), "r"(k),
                        "r"(item_output_row), "r"(bar) : "memory");
    }
}

__device__ inline int logical_row(int row) {
    return (row & ~31) + 4 * (row % 8) + (row % 32) / 8;
}

__device__ inline void sync_epilogue() {
    asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ inline void release_accumulator(uint64_t* empty) {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n"
                 "tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncwarp();
    if (threadIdx.x % 32 == 0) arrive(empty);
}

__device__ inline unsigned ue8m0_round_up(float peak) {
    unsigned bits = __float_as_uint(peak * (1.0f / 448.0f));
    return (bits >> 23) + ((bits & 0x7fffff) != 0);
}

template <int N>
__device__ __forceinline__ void activate(Pipeline<N>& pipe, int item_v, int item_tile,
                                         int item_count, int item_output_row, Params p,
                                         unsigned acc, uint64_t* empty) {
    int row = threadIdx.x - 128, warp = row / 32, lane = row % 32;
    float d[N];
    if (item_count <= 8) {
        float d8[8];
        load_accumulator_n<8>(acc + ((row & ~31) << 16), d8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = d8[i];
    } else if constexpr (N == 32) {
        if (item_count <= 16) {
            float d16[16];
            load_accumulator_n<16>(acc + ((row & ~31) << 16), d16);
            #pragma unroll
            for (int i = 0; i < 16; ++i) d[i] = d16[i];
        } else {
            load_accumulator_n<32>(acc + ((row & ~31) << 16), d);
        }
    } else {
        load_accumulator_n(acc + ((row & ~31) << 16), d);
    }
    release_accumulator(empty);

    int col = item_tile * 64 + logical_row(row) / 2;
    int scale_col = col / 32;
    bool up = !(lane & 8);
    int chunks = (item_count + 7) / 8;
#pragma unroll
    for (int c = 0; c < N / 8; ++c) {
        if (c >= chunks) break;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int n = c * 8 + j;
            if (n >= item_count) break;
            float value = d[n];
            float gate = __shfl_down_sync(0xffffffff, value, 8);
            float a = 0.f;
            if (up) {
                float g = 2.f * tanh_approx(gate * .25f) * (1.f + tanh_approx(gate * .5f));
                a = g * (25.f * tanh_approx(value * .04f));
            }
            d[n] = a;
            unsigned peak = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(a)));
            if (!lane) pipe.amax[warp][n] = __uint_as_float(peak);
        }
    }
    // Single sync per quant-block pair (warps 4/5 and 6/7) across all tokens.
    asm volatile("bar.sync %0, 64;" :: "r"(2 + warp / 2) : "memory");
#pragma unroll
    for (int c = 0; c < N / 8; ++c) {
        if (c >= chunks) break;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int n = c * 8 + j;
            if (n >= item_count) break;
            unsigned peak = max(__float_as_uint(pipe.amax[warp][n]),
                                __float_as_uint(pipe.amax[warp ^ 1][n]));
            unsigned sb = ue8m0_round_up(__uint_as_float(peak));
            // Finite SiTU is bounded by 100. A NaN peak rounds to exponent 256
            // in the original quantizer (byte zero, inverse scale 2^-129).
            float inv = __uint_as_float(sb == 256 ? 0x00100000u : ((254u - sb) << 23));
            if (up)
                p.act[size_t(item_output_row + n) * p.inter + col] =
                    __nv_fp8_e4m3(d[n] * inv).__x;
            if (!(warp & 1) && !lane)
                p.act_sf[(size_t(item_v) * (p.inter / 128) + scale_col / 4) * 512
                         + 16 * n + scale_col % 4] = static_cast<uint8_t>(sb);
        }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    sync_epilogue();
    if (!row)
        asm volatile("red.async.release.gpu.global.add.u32 [%0], 1;"
                     :: "l"(p.fc1_done + item_v) : "memory");
}

template <int N, int Boxes>
__device__ inline void project(int item_tile, int item_count, int item_output_row,
                               Params p, unsigned acc, uint64_t* empty) {
    constexpr int cols = Boxes * N > 32 ? 32 : Boxes * N;
    int row = threadIdx.x - 128;
    float d[Boxes * N / cols][cols];
    if (item_count <= 8) {
        #pragma unroll
        for (int i = 0; i < Boxes; ++i) {
            float d8[8];
            load_accumulator_n<8>(acc + ((row & ~31) << 16) + i * N, d8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) d[i * N / cols][i * N % cols + j] = d8[j];
        }
    } else if constexpr (N == 32 && Boxes == 2) {
        if (item_count <= 16) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float d16[16];
                load_accumulator_n<16>(acc + ((row & ~31) << 16) + i * 32, d16);
                #pragma unroll
                for (int j = 0; j < 16; ++j) d[i][j] = d16[j];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                load_accumulator_n<32>(acc + ((row & ~31) << 16) + i * 32, d[i]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < Boxes * N / cols; ++i)
            load_accumulator_n(acc + ((row & ~31) << 16) + i * cols, d[i]);
    }
    release_accumulator(empty);
    int chunks = (item_count + 7) / 8;
#pragma unroll
    for (int b = 0; b < Boxes; ++b) {
        int col = item_tile * 256 + b * 128 + logical_row(row);
#pragma unroll
        for (int c = 0; c < N / 8; ++c) {
            if (c >= chunks) break;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int n = c * 8 + j;
                if (n < item_count)
                    p.gemm2_out[size_t(item_output_row + n) * p.hidden + col] =
                        __float2bfloat16_rn(d[b * N / cols][b * N % cols + n]);
            }
        }
    }
}

template <int N>
struct StageCursor {
    static constexpr int stages = Pipeline<N>::stages;
    int slot = 0, phase = 0;
    bool wrapped = false;

    __device__ void wait_consumed(Pipeline<N>& pipe) const {
        if (wrapped) wait_barrier(&pipe.consumed[slot], phase ^ 1);
    }
    __device__ void advance() {
        if (++slot == stages) {
            slot = 0;
            phase ^= 1;
            wrapped = true;
        }
    }
};

__device__ inline uint4 read_scale_words(const unsigned* src, int count) {
    if (count >= 4 && !(reinterpret_cast<uintptr_t>(src) & 15))
        return *reinterpret_cast<const uint4*>(src);
    // The public scale tensor requires only four-byte alignment.
    return {src[0], count > 1 ? src[1] : 0, count > 2 ? src[2] : 0,
            count > 3 ? src[3] : 0};
}

template <int N>
__device__ inline void publish_scales(Pipeline<N>& pipe, StageCursor<N>& ring,
                                      unsigned x, unsigned y, bool pair) {
    ring.wait_consumed(pipe);
    int lane = threadIdx.x % 32;
    auto& xs = pipe.stage[ring.slot].xs;
    reinterpret_cast<uint4*>(xs[0])[lane] = {x, 0, 0, 0};
    if (pair) reinterpret_cast<uint4*>(xs[1])[lane] = {y, 0, 0, 0};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!lane) arrive(&pipe.ready[ring.slot]);
    ring.advance();
}

// Seven vectors hold a complete primary-shape token. Wider rows reuse these
// registers a window at a time; each inner stage consumes register words only.
template <int N>
__device__ __forceinline__ void activation_scales(Pipeline<N>& pipe, StageCursor<N>& ring,
                                         const unsigned* src, int atoms, bool reuse,
                                         uint4 (&cache)[7]) {
    for (int base = 0; base < atoms; base += 28) {
        int count = min(28, atoms - base);
        if (!reuse) {
#pragma unroll
            for (int i = 0; i < 7; ++i)
                if (4 * i < count)
                    cache[i] = read_scale_words(src + base + 4 * i, count - 4 * i);
        }
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            if (4 * i < count)
                publish_scales(pipe, ring, cache[i].x, cache[i].y, 4 * i + 1 < count);
            if (4 * i + 2 < count)
                publish_scales(pipe, ring, cache[i].z, cache[i].w, 4 * i + 3 < count);
        }
    }
}

enum class Role { Tma, Mma, Scales, Epilogue };

template <Role R, bool Down, int N, int kHidden, int kInter>
__device__ inline void run_phase(Pipeline<N>& pipe, Params p, const CUtensorMap* weights,
                                 const CUtensorMap* xmap, uint64_t policy,
                                 unsigned& seq, StageCursor<N>& ring,
                                 const CUtensorMap* act16 = nullptr, const CUtensorMap* act8 = nullptr) {
    const int hidden = kHidden ? kHidden : p.hidden;
    const int inter = kInter ? kInter : p.inter;
    int lane = threadIdx.x % 32, cur_v = -1;
    const unsigned* token_scales = nullptr;
    uint4 cache[7];
    for (;; ++seq) {
        int slot = seq % kInfoDepth, buf = seq % 2;
        wait_barrier(&pipe.published[slot], (seq / kInfoDepth) & 1);
        const auto& inf = pipe.info[slot];
        const int item_v = inf.v;
        const bool item_down = inf.down;
        if (item_v < 0 || item_down != Down) return;
        const int item_tile = inf.tile;
        const int item_row = inf.row;
        const int item_count = inf.count;
        const int item_output_row = inf.output_row;

        int pair = Down ? (kHidden && (kHidden % 256 == 0) ? 2 : min(2, hidden / 128 - 2 * item_tile)) : 1;
        unsigned acc = pipe.tmem + buf * 2 * N;
        if constexpr (R == Role::Epilogue) {
            sync_epilogue();
            if (threadIdx.x == 128) arrive(&pipe.info_empty[slot]);
            wait_barrier(&pipe.full[buf], (seq / 2) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if constexpr (!Down) activate(pipe, item_v, item_tile, item_count, item_output_row, p, acc, &pipe.tmem_empty[buf]);
            else if (pair == 2) project<N, 2>(item_tile, item_count, item_output_row, p, acc, &pipe.tmem_empty[buf]);
            else project<N, 1>(item_tile, item_count, item_output_row, p, acc, &pipe.tmem_empty[buf]);
        } else if constexpr (R == Role::Scales && !Down) {
            const int atoms = hidden / 128;
            bool reuse = cur_v == item_v && atoms <= 28;
            if (cur_v != item_v) {
                int token = inf.tok[min(lane, item_count - 1)];
                token_scales = reinterpret_cast<const unsigned*>(p.xs) + size_t(token) * atoms;
                cur_v = item_v;
            }
            if (atoms == 28)
                activation_scales(pipe, ring, token_scales, 28, reuse, cache);
            else
                activation_scales(pipe, ring, token_scales, atoms, reuse, cache);
        } else {
            if constexpr (R == Role::Mma) {
                if (seq >= 2) wait_barrier(&pipe.tmem_empty[buf], ((seq / 2) - 1) & 1);
            }
            const int atoms = (Down ? inter : hidden) / 128;
            for (int k = 0; k < atoms; k += Down ? 1 : 2) {
                int s = ring.slot;
                int boxes = Down ? pair : (kHidden && (kHidden % 256 == 0) ? 2 : min(2, atoms - k));
                auto& stage = pipe.stage[s];
                if constexpr (R == Role::Tma) {
                    ring.wait_consumed(pipe);
                    load_stage<Down, N, kHidden, kInter>(
                        stage, shared_addr(&pipe.ready[s]), inf,
                        item_row, item_count, item_output_row,
                        p, k * 128, boxes, weights, xmap, policy, act16, act8);
                } else if constexpr (R == Role::Scales) {
                    ring.wait_consumed(pipe);
                    unsigned bar = shared_addr(&pipe.ready[s]);
                    expect_tx(bar, 512);
                    const auto* src = p.act_sf + (size_t(item_v) * atoms + k) * 512;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], 512, [%2];"
                                 :: "r"(shared_addr(stage.xs[0])),
                                    "l"(src), "r"(bar) : "memory");
                } else {
                    wait_barrier(&pipe.ready[s], ring.phase);
                    if (elect_one_lane()) {
                        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                        unsigned scales = pipe.tmem + 4 * N + 16 * s;
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            if (b >= boxes) break;
                            copy_scales(scales + b * 4, stage.ws[b]);
                            if constexpr (!Down) copy_scales(scales + 8 + b * 4, stage.xs[b]);
                        }
                        if constexpr (Down) copy_scales(scales + 8, stage.xs[0]);
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            if (b >= boxes) break;
                            unsigned sf_a = scales + b * 4;
                            unsigned sf_b = Down ? scales + 8 : scales + 8 + b * 4;
                            const void* xb = Down ? stage.x[0] : stage.x[b];
                            const unsigned n_eff = (item_count <= 8) ? 8u : ((N == 32 && item_count <= 16) ? 16u : unsigned(N));
                            const unsigned format =
                                (1u << 27) | (1u << 23) | ((n_eff / 8u) << 17) | (5u << 7);
                            const uint64_t ad = descriptor(stage.w[b], true);
                            const uint64_t bd = descriptor(xb, true);
                            const bool first = (k == 0) && (Down || !b);
#pragma unroll
                            for (unsigned kk = 0; kk < 4; ++kk) {
                                unsigned instr = format | (kk << 29) | (kk << 4);
                                asm volatile(
                                    "{ .reg .pred add; setp.ne.u32 add, %6, 0;\n"
                                    "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
                                    "[%0], %1, %2, %3, [%4], [%5], add; }"
                                    :: "r"(acc + (Down ? b * N : 0)),
                                       "l"(ad + 2 * kk), "l"(bd + 2 * kk), "r"(instr),
                                       "r"(sf_a), "r"(sf_b), "r"(int(!first || kk))
                                    : "memory");
                            }
                        }
                        commit(&pipe.consumed[s]);
                    }
                }
                ring.advance();
            }
            if constexpr (R == Role::Mma) {
                if (!lane) arrive(&pipe.info_empty[slot]);
                if (elect_one_lane()) commit(&pipe.full[buf]);
            }
        }
    }
}

template <Role R, int N, int kHidden, int kInter>
__device__ inline void run(Pipeline<N>& pipe, Params p, const CUtensorMap* w1,
                           const CUtensorMap* w2, const CUtensorMap* x, const CUtensorMap* act,
                           uint64_t policy = 0, const CUtensorMap* act16 = nullptr, const CUtensorMap* act8 = nullptr) {
    unsigned seq = 0;
    StageCursor<N> ring;
    if constexpr (R == Role::Tma) {
        if (elect_one_lane()) {
            run_phase<R, false, N, kHidden, kInter>(pipe, p, w1, x, policy, seq, ring);
            run_phase<R, true, N, kHidden, kInter>(pipe, p, w2, act, policy, seq, ring, act16, act8);
        }
    } else if constexpr (R == Role::Scales) {
        run_phase<R, false, N, kHidden, kInter>(pipe, p, w1, x, policy, seq, ring);
        if (elect_one_lane())
            run_phase<R, true, N, kHidden, kInter>(pipe, p, w2, act, policy, seq, ring);
    } else {
        run_phase<R, false, N, kHidden, kInter>(pipe, p, w1, x, policy, seq, ring);
        run_phase<R, true, N, kHidden, kInter>(pipe, p, w2, act, policy, seq, ring);
    }
}

template <int N, int kWords, int kHidden = 0, int kInter = 0>
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(
    const __grid_constant__ CUtensorMap w1, const __grid_constant__ CUtensorMap w2,
    const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap act,
    const __grid_constant__ CUtensorMap act16,
    const __grid_constant__ CUtensorMap act8,
    Params p) {
    static_assert(kThreads >= 3 * 32, "every CTA must contain the scheduler warp");
    extern __shared__ __align__(1024) uint8_t storage[];
    auto& pipe = *reinterpret_cast<Pipeline<N>*>(storage);
    int t = threadIdx.x, warp = t / 32;
    uint64_t policy = 0;
    if (!t) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n"
                     "prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                     "prefetch.tensormap [%4];\n prefetch.tensormap [%5];"
                     :: "l"(&w1), "l"(&w2), "l"(&x), "l"(&act), "l"(&act16), "l"(&act8) : "memory");
    }
    if (warp == 3)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(shared_addr(&pipe.tmem)), "r"(pipe.columns) : "memory");
    if (t < pipe.stages) {
        init_barrier(&pipe.ready[t], 2);
        init_barrier(&pipe.consumed[t], 1);
    }
    if (t < kInfoDepth) {
        init_barrier(&pipe.published[t], 1);
        init_barrier(&pipe.info_empty[t], 2);
    }
    if (t < 2) {
        init_barrier(&pipe.full[t], 1);
        init_barrier(&pipe.tmem_empty[t], 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    cudaGridDependencySynchronize();

    if (warp == 0) run<Role::Tma, N, kHidden, kInter>(pipe, p, &w1, &w2, &x, &act, policy, &act16, &act8);
    else if (warp == 1) run<Role::Mma, N, kHidden, kInter>(pipe, p, &w1, &w2, &x, &act);
    else if (warp == 2) {
        schedule<N, kWords, kHidden, kInter>(pipe, p);
        __syncwarp();
        // The scheduler has retired all counter accesses; FC2 epilogues may
        // still store their last tiles before the consumer's dependency wait.
        cudaTriggerProgrammaticLaunchCompletion();
    }
    else if (warp == 3) run<Role::Scales, N, kHidden, kInter>(pipe, p, &w1, &w2, &x, &act);
    else run<Role::Epilogue, N, kHidden, kInter>(pipe, p, &w1, &w2, &x, &act);

    __syncthreads();
    if (warp == 3)
        asm volatile("tcgen05.fence::after_thread_sync;\n"
                     "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(pipe.tmem), "r"(pipe.columns) : "memory");
}

// Value-only lanes keep packet conversion and accumulation scalarizable.
// Never reinterpret the address of a local aggregate as a packet.
struct Float8 {
    float2 v0, v1, v2, v3;
};

__device__ __forceinline__ __nv_bfloat162 word_to_bf16x2(uint32_t word) {
    return __halves2bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(word)),
                             __ushort_as_bfloat16(static_cast<unsigned short>(word >> 16)));
}

__device__ __forceinline__ uint32_t bf16x2_to_word(__nv_bfloat162 value) {
    return uint32_t(__bfloat16_as_ushort(__low2bfloat16(value))) |
           (uint32_t(__bfloat16_as_ushort(__high2bfloat16(value))) << 16);
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t word) {
    return __bfloat1622float2(word_to_bf16x2(word));
}

__device__ __forceinline__ uint32_t float2_to_bf16x2(float2 value) {
    return bf16x2_to_word(__float22bfloat162_rn(value));
}

__device__ __forceinline__ Float8 unpack_bf16_vector(uint4 v) {
    return {bf16x2_to_float2(v.x), bf16x2_to_float2(v.y),
            bf16x2_to_float2(v.z), bf16x2_to_float2(v.w)};
}

__device__ __forceinline__ uint4 pack_bf16_vector(Float8 v) {
    return make_uint4(float2_to_bf16x2(v.v0), float2_to_bf16x2(v.v1),
                      float2_to_bf16x2(v.v2), float2_to_bf16x2(v.v3));
}

__device__ __forceinline__ float2 add_pair(float2 a, float2 b) {
    return {a.x + b.x, a.y + b.y};
}

__device__ __forceinline__ Float8 add_vector(Float8 a, Float8 b) {
    return {add_pair(a.v0, b.v0), add_pair(a.v1, b.v1),
            add_pair(a.v2, b.v2), add_pair(a.v3, b.v3)};
}

__device__ __forceinline__ float2 weighted_pair(float2 sum, float2 x, float weight) {
    return {fmaf(x.x, weight, sum.x), fmaf(x.y, weight, sum.y)};
}

// Contiguous tensors may begin at a non-vector-aligned storage offset.
__device__ __forceinline__ uint4 load_bf16_vector(const __nv_bfloat16* ptr) {
    if (reinterpret_cast<uintptr_t>(ptr) % 16 == 0) return *reinterpret_cast<const uint4*>(ptr);
    return make_uint4(bf16x2_to_word(__halves2bfloat162(ptr[0], ptr[1])),
                      bf16x2_to_word(__halves2bfloat162(ptr[2], ptr[3])),
                      bf16x2_to_word(__halves2bfloat162(ptr[4], ptr[5])),
                      bf16x2_to_word(__halves2bfloat162(ptr[6], ptr[7])));
}

__device__ __forceinline__ void store_bf16_vector(__nv_bfloat16* ptr, uint4 v) {
    if (reinterpret_cast<uintptr_t>(ptr) % 16 == 0) {
        *reinterpret_cast<uint4*>(ptr) = v;
    } else {
        ptr[0] = __ushort_as_bfloat16(static_cast<unsigned short>(v.x));
        ptr[1] = __ushort_as_bfloat16(static_cast<unsigned short>(v.x >> 16));
        ptr[2] = __ushort_as_bfloat16(static_cast<unsigned short>(v.y));
        ptr[3] = __ushort_as_bfloat16(static_cast<unsigned short>(v.y >> 16));
        ptr[4] = __ushort_as_bfloat16(static_cast<unsigned short>(v.z));
        ptr[5] = __ushort_as_bfloat16(static_cast<unsigned short>(v.z >> 16));
        ptr[6] = __ushort_as_bfloat16(static_cast<unsigned short>(v.w));
        ptr[7] = __ushort_as_bfloat16(static_cast<unsigned short>(v.w >> 16));
    }
}

template <int kTopK, int kLoadBatch = 4>
__device__ __forceinline__ uint4 finalize_vector(
        const __nv_bfloat16* gemm2_out, int hidden, int top_k, int vec,
        const int* rows, const float* weights) {
    static_assert(kLoadBatch == 4 || kLoadBatch == 8 || kLoadBatch == 16);
    Float8 sum{};
    const auto* base = reinterpret_cast<const uint4*>(gemm2_out);
    const size_t stride = hidden / 8;
    if constexpr (kTopK == 16) {
        // Gather each batch before the ordered FP32 accumulation k=0..15.
#pragma unroll
        for (int g = 0; g < 16; g += kLoadBatch) {
            int indices[kLoadBatch];
            float scores[kLoadBatch];
            uint4 values[kLoadBatch];
#pragma unroll
            for (int j = 0; j < kLoadBatch; ++j) {
                indices[j] = rows[g + j];
                scores[j] = weights[g + j];
                values[j] = indices[j] >= 0 ? base[size_t(indices[j]) * stride + vec]
                                            : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int j = 0; j < kLoadBatch; ++j) {
                if (indices[j] >= 0) {
                    const Float8 x = unpack_bf16_vector(values[j]);
                    const float weight = scores[j];
                    sum.v0 = weighted_pair(sum.v0, x.v0, weight);
                    sum.v1 = weighted_pair(sum.v1, x.v1, weight);
                    sum.v2 = weighted_pair(sum.v2, x.v2, weight);
                    sum.v3 = weighted_pair(sum.v3, x.v3, weight);
                }
            }
        }
        return pack_bf16_vector(sum);
    }
    const int count = kTopK ? kTopK : top_k;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        int row = rows[k];
        if (row < 0) continue;
        const Float8 x = unpack_bf16_vector(base[size_t(row) * stride + vec]);
        const float weight = weights[k];
        sum.v0 = weighted_pair(sum.v0, x.v0, weight);
        sum.v1 = weighted_pair(sum.v1, x.v1, weight);
        sum.v2 = weighted_pair(sum.v2, x.v2, weight);
        sum.v3 = weighted_pair(sum.v3, x.v3, weight);
    }
    return pack_bf16_vector(sum);
}

template <int kTopK>
__global__ void finalize_kernel(Params p, __nv_bfloat16* out) {
    const int token = blockIdx.y;
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int* rows = p.expanded_idx + token * p.top_k;
    const float* weights = p.scores + token * p.top_k;
    constexpr int cache_size = kTopK ? kTopK : 32;
    __shared__ int cached_rows[cache_size];
    __shared__ float cached_weights[cache_size];
    const int count = kTopK ? kTopK : p.top_k;
    if (count <= cache_size && threadIdx.x < count)
        cached_weights[threadIdx.x] = weights[threadIdx.x];
    cudaGridDependencySynchronize();
    if (count <= cache_size) {
        if (threadIdx.x < count) cached_rows[threadIdx.x] = rows[threadIdx.x];
        __syncthreads();
        rows = cached_rows;
        weights = cached_weights;
    }
    if (vec < p.hidden / 8)
        reinterpret_cast<uint4*>(out)[size_t(token) * (p.hidden / 8) + vec] =
            finalize_vector<kTopK>(p.gemm2_out, p.hidden, p.top_k, vec, rows, weights);
}

}  // namespace mxfp4_decode
