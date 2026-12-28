#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>

namespace {

constexpr int TopK = 2048;
constexpr int kThreadsPerBlock = 1024;
constexpr int kSmemInputSize = 4096;
constexpr int kCachedPages = 256;
constexpr size_t kSmem = 2 * kSmemInputSize * sizeof(uint64_t);

struct FastTopKParams {
  const float* input;
  int32_t* indices;
  const int32_t* lengths;
  const int32_t* num_valid_tokens;
  const int32_t* row_starts;
  int64_t input_stride;
  bool has_valid_tokens;
  bool has_row_starts;
};

struct LogicalIndexWriter {
  int32_t* indices;
  int32_t row_start;
  __device__ __forceinline__ void operator()(int pos, int idx) const {
    indices[pos] = (idx >= 0) ? (idx + row_start) : -1;
  }
};

struct __align__(32) dsa_u64x4_t {
  uint64_t a, b, c, d;
};

__device__ __forceinline__ dsa_u64x4_t dsa_ld_256_evict_first(const void* ptr) {
  dsa_u64x4_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64 {%0, %1, %2, %3}, [%4];"
      : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d)
      : "l"(ptr));
#else
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 lo = __ldcs(p);
  const uint4 hi = __ldcs(p + 1);
  r.a = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
  r.b = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
  r.c = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
  r.d = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
#endif
  return r;
}

__device__ __forceinline__ void dsa_st_256_cs(void* ptr, const dsa_u64x4_t& v) {
  uint4* p = reinterpret_cast<uint4*>(ptr);
  const uint4* s = reinterpret_cast<const uint4*>(&v);
  __stcs(p, s[0]);
  __stcs(p + 1, s[1]);
}

template <typename Page>
struct PhysicalIndexWriter {
  const Page* pages;
  const Page* cached_pages;
  int32_t* physical;
  int64_t max_pages;
  int64_t page_size;
  int32_t cached_page_count;
  int32_t page_shift;
  int32_t page_mask;
  int length;
  int selected_len;
  bool clamp_long_indices;
  bool safe_empty;

  __device__ __forceinline__ void operator()(int pos, int idx) const {
    int32_t logical = idx;
    if (length > TopK && clamp_long_indices) {
      const int32_t max_idx = length > 0 ? (length - 1) : 0;
      if (logical > max_idx) logical = max_idx;
    }
    int64_t token = -1;
    if (pos < selected_len && logical >= 0 && logical < length) {
      int64_t page;
      int64_t off;
      if (page_shift == 0) {
        page = static_cast<int64_t>(logical);
        off = 0;
      } else if (page_shift > 0) {
        page = static_cast<int64_t>(logical >> page_shift);
        off = static_cast<int64_t>(logical & page_mask);
      } else {
        page = static_cast<int64_t>(logical) / page_size;
        off = static_cast<int64_t>(logical) % page_size;
      }
      if (page < max_pages) {
        const int64_t physical_page = static_cast<int64_t>(
            page < cached_page_count ? cached_pages[page] : __ldg(pages + page));
        if (physical_page >= 0) {
          token = (page_shift >= 0) ? ((physical_page << page_shift) + off)
                                    : (physical_page * page_size + off);
        }
      }
    }
    if (safe_empty && selected_len == 0 && pos == 0) token = 0;
    physical[pos] = static_cast<int32_t>(token);
  }
};

template <typename Writer>
__device__ __forceinline__ void dense_prefix_topk(Writer write, int32_t length) {
  const int tid = threadIdx.x;
  for (int i = tid; i < TopK; i += kThreadsPerBlock) {
    write(i, (i < length) ? i : -1);
  }
}

__device__ __forceinline__ uint16_t score_to_u10_key(float x) {
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint16_t>(key >> 6);
}

__device__ __forceinline__ uint32_t score_to_u32_key(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int warp_atomic_inc(int* addr, bool active) {
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  if (!mask) return 0;
  const int leader = __ffs(mask) - 1;
  int base = 0;
  if ((threadIdx.x & 31) == leader) {
    base = atomicAdd(addr, __popc(mask));
  }
  base = __shfl_sync(0xffffffffu, base, leader);
  const unsigned lane_mask = (1u << (threadIdx.x & 31)) - 1u;
  return base + __popc(mask & lane_mask);
}

__device__ __forceinline__ int warp_atomic_dec(int* addr, bool active) {
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  if (!mask) return 0;
  const int leader = __ffs(mask) - 1;
  int base = 0;
  if ((threadIdx.x & 31) == leader) {
    base = atomicAdd(addr, -__popc(mask));
  }
  base = __shfl_sync(0xffffffffu, base, leader);
  const unsigned lane_mask = (1u << (threadIdx.x & 31)) - 1u;
  return base - __popc(mask & lane_mask);
}

template <typename Writer>
__device__ __forceinline__ void radix_topk_2048(
    const float* input,
    Writer write,
    int32_t length,
    int* histogram) {
  int topk = TopK;
  constexpr int BLOCK_SIZE = kThreadsPerBlock;
  constexpr int RADIX = 1024;
  constexpr int SMEM_INPUT_SIZE = kSmemInputSize;

  __shared__ int warp_totals[32];
  alignas(128) __shared__ int counter;
  alignas(128) __shared__ int threshold_bin_id;
  alignas(128) __shared__ int next_topk_s;
  alignas(128) __shared__ int num_input[2];
  extern __shared__ uint64_t input_pair[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  if ((reinterpret_cast<uintptr_t>(input) & 31) == 0) {
    const int vec8_len = length >> 3;
    const float4* input_v4 = reinterpret_cast<const float4*>(input);
    for (int v = tx; v < vec8_len; v += BLOCK_SIZE) {
      const float4 q0 = __ldg(input_v4 + (v << 1));
      const float4 q1 = __ldg(input_v4 + (v << 1) + 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q0.x))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q0.y))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q0.z))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q0.w))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q1.x))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q1.y))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q1.z))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q1.w))], 1);
    }
    const int tail_idx = (vec8_len << 3) + tx;
    if (tail_idx < length) {
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(input[tail_idx]))], 1);
    }
  } else if ((reinterpret_cast<uintptr_t>(input) & 15) == 0) {
    const int vec_len = length >> 2;
    const float4* input_v4 = reinterpret_cast<const float4*>(input);
    for (int v = tx; v < vec_len; v += BLOCK_SIZE) {
      const float4 q = __ldg(input_v4 + v);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q.x))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q.y))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q.z))], 1);
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(q.w))], 1);
    }
    const int tail_idx = (vec_len << 2) + tx;
    if (tail_idx < length) {
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(input[tail_idx]))], 1);
    }
  } else {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      atomicAdd(&histogram[static_cast<int>(score_to_u10_key(input[idx]))], 1);
    }
  }
  __syncthreads();

  struct SuffixCount { int value, next; };
  auto run_cumsum = [&] {
    const int lane = tx & 31;
    const int warp = tx >> 5;
    int bin_count = histogram[tx];
    int suffix = bin_count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
      const int other = __shfl_down_sync(0xffffffffu, suffix, offset);
      if (lane + offset < 32) suffix += other;
    }
    if (lane == 0) warp_totals[warp] = suffix;
    __syncthreads();
    if (warp == 0) {
      const int total = warp_totals[lane];
      int tail = total;
      #pragma unroll
      for (int offset = 1; offset < 32; offset *= 2) {
        const int other = __shfl_down_sync(0xffffffffu, tail, offset);
        if (lane + offset < 32) tail += other;
      }
      warp_totals[lane] = tail - total;
    }
    __syncthreads();
    suffix += warp_totals[warp];
    histogram[tx] = 0;
    return SuffixCount{suffix, suffix - bin_count};
  };

  const auto suffix = run_cumsum();
  if (suffix.value > topk && suffix.next <= topk) {
    threshold_bin_id = tx;
    next_topk_s = topk - suffix.next;
    num_input[0] = 0;
    counter = 0;
  }
  __syncthreads();

  int threshold_bin = threshold_bin_id;
  topk = next_topk_s;
  const int length_limit = ((length + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

  if (topk == 0) {
    if ((reinterpret_cast<uintptr_t>(input) & 31) == 0) {
      auto emit_gt = [&](float raw, int idx, bool valid) {
        const bool take = valid && (static_cast<int>(score_to_u10_key(raw)) > threshold_bin);
        const int pos = warp_atomic_inc(&counter, take);
        if (take) write(pos, idx);
      };
      const int vec8_len = length >> 3;
      const int vec8_limit = ((vec8_len + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
      for (int v = tx; v < vec8_limit; v += BLOCK_SIZE) {
        const bool valid = (v < vec8_len);
        const int base = v << 3;
        dsa_u64x4_t pack{0ull, 0ull, 0ull, 0ull};
        if (valid) {
          pack = dsa_ld_256_evict_first(input + base);
        }
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.a)), base + 0, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.a >> 32)), base + 1, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.b)), base + 2, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.b >> 32)), base + 3, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.c)), base + 4, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.c >> 32)), base + 5, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.d)), base + 6, valid);
        emit_gt(__uint_as_float(static_cast<uint32_t>(pack.d >> 32)), base + 7, valid);
      }
      {
        const int idx = (vec8_len << 3) + tx;
        const bool valid = (idx < length);
        emit_gt(valid ? input[idx] : 0.0f, idx, valid);
      }
    } else {
      for (int idx = tx; idx < length_limit; idx += BLOCK_SIZE) {
        const bool take = (idx < length) && (static_cast<int>(score_to_u10_key(input[idx])) > threshold_bin);
        const int pos = warp_atomic_inc(&counter, take);
        if (take) write(pos, idx);
      }
    }
    __syncthreads();
    return;
  }

  // For finite normal FP16 bins away from the exponent-rounding boundary
  // (mant_top2 != 0), all FP32 inputs share an identical top-8 u32_key byte.
  const int bin8 = threshold_bin >> 2;
  const bool skip_round0 =
      (bin8 >= 0x84 && bin8 <= 0xFB && (bin8 & 3) != 0) ||
      (bin8 >= 0x04 && bin8 <= 0x7B && (bin8 & 3) != 3);
  const int num_rounds = skip_round0 ? 3 : 4;
  const int seed_shift = skip_round0 ? 14 : 22;

  if ((reinterpret_cast<uintptr_t>(input) & 31) == 0) {
    auto emit_gt_eq = [&](float raw, int idx, bool valid) {
      const int bin = valid ? static_cast<int>(score_to_u10_key(raw)) : -1;
      const bool gt = valid && (bin > threshold_bin);
      const bool eq = valid && (bin == threshold_bin);
      const int gt_pos = warp_atomic_inc(&counter, gt);
      if (gt) write(gt_pos, idx);
      const int eq_pos = warp_atomic_inc(&num_input[0], eq);
      if (eq && eq_pos < SMEM_INPUT_SIZE) {
        const uint32_t u32_key = score_to_u32_key(raw);
        input_pair[0][eq_pos] = (static_cast<uint64_t>(u32_key) << 32) | static_cast<uint32_t>(idx);
        const int sub_bin = static_cast<int>((u32_key >> seed_shift) & 0x3FFu);
        atomicAdd(&histogram[sub_bin], 1);
      }
    };
    const int vec8_len = length >> 3;
    const int vec8_limit = ((vec8_len + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    for (int v = tx; v < vec8_limit; v += BLOCK_SIZE) {
      const bool valid = (v < vec8_len);
      const int base = v << 3;
      dsa_u64x4_t pack{0ull, 0ull, 0ull, 0ull};
      if (valid) {
        pack = dsa_ld_256_evict_first(input + base);
      }
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.a)), base + 0, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.a >> 32)), base + 1, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.b)), base + 2, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.b >> 32)), base + 3, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.c)), base + 4, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.c >> 32)), base + 5, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.d)), base + 6, valid);
      emit_gt_eq(__uint_as_float(static_cast<uint32_t>(pack.d >> 32)), base + 7, valid);
    }
    {
      const int idx = (vec8_len << 3) + tx;
      const bool valid = (idx < length);
      emit_gt_eq(valid ? input[idx] : 0.0f, idx, valid);
    }
  } else {
    for (int idx = tx; idx < length_limit; idx += BLOCK_SIZE) {
      float raw = 0.0f;
      int bin = -1;
      if (idx < length) {
        raw = input[idx];
        bin = static_cast<int>(score_to_u10_key(raw));
      }
      const bool gt = (idx < length) && (bin > threshold_bin);
      const bool eq = (idx < length) && (bin == threshold_bin);
      const int gt_pos = warp_atomic_inc(&counter, gt);
      if (gt) write(gt_pos, idx);
      const int eq_pos = warp_atomic_inc(&num_input[0], eq);
      if (eq && eq_pos < SMEM_INPUT_SIZE) {
        const uint32_t u32_key = score_to_u32_key(raw);
        input_pair[0][eq_pos] = (static_cast<uint64_t>(u32_key) << 32) | static_cast<uint32_t>(idx);
        const int sub_bin = static_cast<int>((u32_key >> seed_shift) & 0x3FFu);
        atomicAdd(&histogram[sub_bin], 1);
      }
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < num_rounds; ++r) {
    __shared__ int last_remain;
    const int r_idx = r & 1;
    const int raw_num_input = num_input[r_idx];
    const int clipped_num_input = raw_num_input < SMEM_INPUT_SIZE ? raw_num_input : SMEM_INPUT_SIZE;
    if (raw_num_input <= topk) {
      const int base = counter;
      for (int i = tx; i < clipped_num_input; i += BLOCK_SIZE) {
        const int out_pos = base + i;
        if (out_pos < TopK) {
          write(out_pos, static_cast<int>(input_pair[r_idx][i] & 0xffffffffull));
        }
      }
      __syncthreads();
      break;
    }
    const int clipped_limit = ((clipped_num_input + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    const auto suffix = run_cumsum();
    if (suffix.value > topk && suffix.next <= topk) {
      threshold_bin_id = tx;
      next_topk_s = topk - suffix.next;
      num_input[r_idx ^ 1] = 0;
      last_remain = topk - suffix.next;
    }
    __syncthreads();

    threshold_bin = threshold_bin_id;
    topk = next_topk_s;
    const int is_last = (r == num_rounds - 1);
    const int shift = is_last ? 0 : (seed_shift - r * 10);
    const uint32_t mask = is_last ? (skip_round0 ? 0xFu : 0x3u) : 0x3FFu;
    const int next_is_last = (r + 1 == num_rounds - 1);
    const int next_shift = next_is_last ? 0 : (seed_shift - (r + 1) * 10);
    const uint32_t next_mask = next_is_last ? (skip_round0 ? 0xFu : 0x3u) : 0x3FFu;

    if (topk == 0) {
      for (int i = tx; i < clipped_limit; i += BLOCK_SIZE) {
        int idx = 0;
        bool gt = false;
        if (i < clipped_num_input) {
          const uint64_t pair = input_pair[r_idx][i];
          idx = static_cast<int>(pair & 0xffffffffull);
          const int bin = static_cast<int>((static_cast<uint32_t>(pair >> 32) >> shift) & mask);
          gt = (bin > threshold_bin);
        }
        const int pos = warp_atomic_inc(&counter, gt);
        if (gt) write(pos, idx);
      }
      __syncthreads();
      break;
    }

    for (int i = tx; i < clipped_limit; i += BLOCK_SIZE) {
      uint64_t pair = 0ull;
      int idx = 0;
      int bin = -1;
      uint32_t u32_key = 0u;
      if (i < clipped_num_input) {
        pair = input_pair[r_idx][i];
        idx = static_cast<int>(pair & 0xffffffffull);
        u32_key = static_cast<uint32_t>(pair >> 32);
        bin = static_cast<int>((u32_key >> shift) & mask);
      }
      const bool gt = (i < clipped_num_input) && (bin > threshold_bin);
      const bool eq = (i < clipped_num_input) && (bin == threshold_bin);
      const int gt_pos = warp_atomic_inc(&counter, gt);
      if (gt) write(gt_pos, idx);
      if (is_last) {
        const int rem_pos = warp_atomic_dec(&last_remain, eq);
        if (eq && rem_pos > 0) {
          write(TopK - rem_pos, idx);
        }
      } else {
        const int eq_pos = warp_atomic_inc(&num_input[r_idx ^ 1], eq);
        if (eq && eq_pos < SMEM_INPUT_SIZE) {
          input_pair[r_idx ^ 1][eq_pos] = pair;
          const int sub_bin = static_cast<int>((u32_key >> next_shift) & next_mask);
          atomicAdd(&histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void prepare_topk(int* histogram, FastTopKParams& params) {
  histogram[threadIdx.x] = 0;
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : "+l"(params.input), "+l"(params.lengths),
               "+l"(params.num_valid_tokens), "+l"(params.row_starts) :: "memory");
#endif
}

__device__ __forceinline__ void finish_topk() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_2048_kernel(FastTopKParams params) {
  __shared__ int histogram[1024];
  prepare_topk(histogram, params);
  const int64_t bid = blockIdx.x;
  const bool valid_row = !params.has_valid_tokens || bid < params.num_valid_tokens[0];
  const int32_t row_start = (params.has_row_starts && valid_row) ? params.row_starts[bid] : 0;
  const LogicalIndexWriter write{params.indices + bid * TopK, row_start};
  if (!valid_row) {
    dense_prefix_topk(write, 0);
  } else {
    const int32_t length = params.lengths[bid];
    const float* row_scores = params.input + bid * params.input_stride;
    if (length <= TopK) dense_prefix_topk(write, length);
    else radix_topk_2048(row_scores, write, length, histogram);
  }
  finish_topk();
}

template <typename Page>
__global__ __launch_bounds__(kThreadsPerBlock)
void topk_2048_transform_kernel(
    FastTopKParams params, const Page* pages, int32_t* selected_lengths,
    int64_t max_pages, int64_t page_size, int32_t page_shift, int32_t page_mask,
    bool clamp_long_indices, bool safe_empty) {
  __shared__ int histogram[1024];
  __shared__ Page s_pages[kCachedPages];
  prepare_topk(histogram, params);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("" : "+l"(pages) :: "memory");
#endif
  const int64_t bid = blockIdx.x;
  const Page* row_pages = pages + bid * max_pages;
  const int32_t cached_count = static_cast<int32_t>(max_pages < kCachedPages ? max_pages : kCachedPages);
  if (threadIdx.x < cached_count) {
    s_pages[threadIdx.x] = __ldg(row_pages + threadIdx.x);
  }
  const bool valid = !params.has_valid_tokens || bid < params.num_valid_tokens[0];
  const int length = valid ? params.lengths[bid] : 0;
  const int selected_len = max(0, min(length, TopK));
  if (threadIdx.x == 0) {
    selected_lengths[bid] = safe_empty && selected_len == 0 ? 1 : selected_len;
  }
  __syncthreads();
  int32_t* row_out = params.indices + bid * TopK;
  const PhysicalIndexWriter<Page> write{
      row_pages, s_pages, row_out,
      max_pages, page_size, cached_count, page_shift, page_mask,
      length, selected_len, clamp_long_indices, safe_empty};
  if (length <= TopK) {
    dense_prefix_topk(write, selected_len);
  } else {
    radix_topk_2048(params.input + bid * params.input_stride, write, length, histogram);
  }
  finish_topk();
}

template <typename Kernel, typename... Args>
void launch_topk(int64_t batch, Kernel kernel, Args... args) {
  if (batch == 0) return;
  int device;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  const auto* props = at::cuda::getDeviceProperties(device);
  {
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, bool> checked;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(device, reinterpret_cast<const void*>(kernel));
    if (checked.find(key) == checked.end()) {
      cudaFuncAttributes attrs{};
      C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
      TORCH_CHECK(attrs.localSizeBytes == 0, "top-k requires zero local-memory usage");
      TORCH_CHECK(props->sharedMemPerBlockOptin >= kSmem,
                  "top-k requires opt-in dynamic shared memory >= ", kSmem, " bytes");
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
      checked.emplace(key, true);
    }
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(batch));
  cfg.blockDim = dim3(kThreadsPerBlock);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr{};
  if (props->major >= 9) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

}  // namespace

void fast_topk_2048_out(
    torch::Tensor score,
    torch::Tensor lengths,
    torch::Tensor indices,
    c10::optional<torch::Tensor> num_valid_tokens,
    c10::optional<torch::Tensor> row_starts) {
  TORCH_CHECK(score.is_cuda(), "score must be CUDA");
  TORCH_CHECK(lengths.is_cuda(), "lengths must be CUDA");
  TORCH_CHECK(indices.is_cuda(), "indices must be CUDA");
  TORCH_CHECK(score.dtype() == torch::kFloat32, "score must be float32");
  TORCH_CHECK(lengths.dtype() == torch::kInt32, "lengths must be int32");
  TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");
  TORCH_CHECK(score.dim() == 2 && score.is_contiguous(), "score must be contiguous [B, N]");
  TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous(), "lengths must be contiguous [B]");
  TORCH_CHECK(indices.dim() == 2 && indices.is_contiguous(), "indices must be contiguous [B, 2048]");
  TORCH_CHECK(score.size(0) == lengths.size(0), "score and lengths batch mismatch");
  TORCH_CHECK(indices.size(0) == score.size(0) && indices.size(1) == TopK, "indices shape must be [B, 2048]");

  const int32_t* num_valid_ptr = nullptr;
  const bool has_valid_tokens = num_valid_tokens.has_value() && num_valid_tokens->defined();
  if (has_valid_tokens) {
    TORCH_CHECK(num_valid_tokens->is_cuda(), "num_valid_tokens must be CUDA");
    TORCH_CHECK(num_valid_tokens->dtype() == torch::kInt32, "num_valid_tokens must be int32");
    TORCH_CHECK(num_valid_tokens->numel() == 1, "num_valid_tokens must contain one element");
    num_valid_ptr = num_valid_tokens->data_ptr<int32_t>();
  }

  const int32_t* row_starts_ptr = nullptr;
  const bool has_row_starts = row_starts.has_value() && row_starts->defined();
  if (has_row_starts) {
    TORCH_CHECK(row_starts->is_cuda() && row_starts->device() == score.device(),
                "row_starts must be CUDA on score device");
    TORCH_CHECK(row_starts->dtype() == torch::kInt32 && row_starts->dim() == 1 &&
                row_starts->size(0) == score.size(0) && row_starts->is_contiguous(),
                "row_starts must be contiguous int32 [B]");
    row_starts_ptr = row_starts->data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard device_guard(score.device());
  FastTopKParams params{
      score.data_ptr<float>(),
      indices.data_ptr<int32_t>(),
      lengths.data_ptr<int32_t>(),
      num_valid_ptr,
      row_starts_ptr,
      score.stride(0),
      has_valid_tokens,
      has_row_starts,
  };
  launch_topk(score.size(0), topk_2048_kernel, params);
}

void fast_topk_2048_transform_out(
    torch::Tensor score, torch::Tensor lengths, torch::Tensor primary_page_table,
    torch::Tensor physical_token_ids, torch::Tensor selected_lengths, int64_t page_size,
    c10::optional<torch::Tensor> num_valid_tokens, bool clamp_long_indices, bool safe_empty) {
  TORCH_CHECK(score.is_cuda() && score.dtype() == torch::kFloat32 &&
              score.dim() == 2 && score.is_contiguous(), "score must be contiguous CUDA float32 [B, N]");
  const auto batch = score.size(0);
  TORCH_CHECK(lengths.dtype() == torch::kInt32 && lengths.dim() == 1 &&
              lengths.size(0) == batch && lengths.is_contiguous(), "lengths must be contiguous int32 [B]");
  TORCH_CHECK(primary_page_table.dim() == 2 && primary_page_table.size(0) == batch &&
              primary_page_table.size(1) > 0 && primary_page_table.is_contiguous(),
              "primary_page_table must be contiguous [B, pages] with at least one page column");
  TORCH_CHECK(primary_page_table.dtype() == torch::kInt32 || primary_page_table.dtype() == torch::kInt64,
              "primary_page_table must be int32 or int64");
  TORCH_CHECK(physical_token_ids.dtype() == torch::kInt32 && physical_token_ids.dim() == 2 &&
              physical_token_ids.size(0) == batch && physical_token_ids.size(1) == TopK &&
              physical_token_ids.is_contiguous(), "physical_token_ids must be contiguous int32 [B, 2048]");
  TORCH_CHECK(selected_lengths.dtype() == torch::kInt32 && selected_lengths.dim() == 1 &&
              selected_lengths.size(0) == batch && selected_lengths.is_contiguous(),
              "selected_lengths must be contiguous int32 [B]");
  TORCH_CHECK(page_size > 0, "page_size must be positive");
  for (const auto& tensor : {lengths, primary_page_table, physical_token_ids, selected_lengths}) {
    TORCH_CHECK(tensor.device() == score.device(), "all top-k tensors must share the score device");
  }
  const int32_t* num_valid_ptr = nullptr;
  const bool has_valid_tokens = num_valid_tokens.has_value() && num_valid_tokens->defined();
  if (has_valid_tokens) {
    TORCH_CHECK(num_valid_tokens->device() == score.device() && num_valid_tokens->dtype() == torch::kInt32 &&
                num_valid_tokens->numel() == 1 && num_valid_tokens->is_contiguous(),
                "num_valid_tokens must be one contiguous int32 element on the score device");
    num_valid_ptr = num_valid_tokens->data_ptr<int32_t>();
  }
  c10::cuda::CUDAGuard device_guard(score.device());
  FastTopKParams params{score.data_ptr<float>(), physical_token_ids.data_ptr<int32_t>(),
                       lengths.data_ptr<int32_t>(), num_valid_ptr, nullptr,
                       score.stride(0), has_valid_tokens, false};
  int32_t page_shift = -1;
  int32_t page_mask = 0;
  if ((page_size & (page_size - 1)) == 0 && page_size <= (int64_t(1) << 30)) {
    page_shift = static_cast<int32_t>(__builtin_ctzll(static_cast<unsigned long long>(page_size)));
    page_mask = static_cast<int32_t>(page_size - 1);
  }
  if (primary_page_table.dtype() == torch::kInt32) {
    launch_topk(batch, topk_2048_transform_kernel<int32_t>, params,
                primary_page_table.data_ptr<int32_t>(), selected_lengths.data_ptr<int32_t>(),
                primary_page_table.size(1), page_size, page_shift, page_mask,
                clamp_long_indices, safe_empty);
  } else {
    launch_topk(batch, topk_2048_transform_kernel<int64_t>, params,
                primary_page_table.data_ptr<int64_t>(), selected_lengths.data_ptr<int32_t>(),
                primary_page_table.size(1), page_size, page_shift, page_mask,
                clamp_long_indices, safe_empty);
  }
}

template <typename T>
__device__ __forceinline__ const T* dsa_pdl_acquire_ptr(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("" : "+l"(ptr) :: "memory");
#endif
  return ptr;
}

__device__ __forceinline__ float dsa_warp_sum_f32(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ uint4 dsa_load_bf16_u4(const __nv_bfloat16* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
    return *reinterpret_cast<const uint4*>(ptr);
  }
  uint4 v;
  auto* dst = reinterpret_cast<__nv_bfloat16*>(&v);
  #pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
  return v;
}

__global__ __launch_bounds__(192, 4) void strided_rmsnorm_bf16_1536_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t x_row_stride,
    float eps) {
  constexpr int kH = 1536;
  constexpr int kWarps = 6;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int col = tid * 8;

  // Preload static RMSNorm weight while preceding GEMM (dsa_front) drains.
  const uint4 w_u4 = *reinterpret_cast<const uint4*>(weight + col);
  const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u4);
  const float2 wf0 = __bfloat1622float2(w2[0]);
  const float2 wf1 = __bfloat1622float2(w2[1]);
  const float2 wf2 = __bfloat1622float2(w2[2]);
  const float2 wf3 = __bfloat1622float2(w2[3]);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  x = dsa_pdl_acquire_ptr(x);

  const uint4 x_u4 = dsa_load_bf16_u4(x + int64_t(row) * x_row_stride + col);
  const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
  const float2 xf0 = __bfloat1622float2(x2[0]);
  const float2 xf1 = __bfloat1622float2(x2[1]);
  const float2 xf2 = __bfloat1622float2(x2[2]);
  const float2 xf3 = __bfloat1622float2(x2[3]);

  float ss = xf0.x * xf0.x + xf0.y * xf0.y
           + xf1.x * xf1.x + xf1.y * xf1.y
           + xf2.x * xf2.x + xf2.y * xf2.y
           + xf3.x * xf3.x + xf3.y * xf3.y;
  ss = dsa_warp_sum_f32(ss);
  __shared__ float s_warp[kWarps];
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  float total = 0.0f;
  #pragma unroll
  for (int w = 0; w < kWarps; ++w) total += s_warp[w];
  const float inv = rsqrtf(total * (1.0f / float(kH)) + eps);

  uint4 out_u4;
  auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
  o2[0] = __float22bfloat162_rn(make_float2(xf0.x * inv * wf0.x, xf0.y * inv * wf0.y));
  o2[1] = __float22bfloat162_rn(make_float2(xf1.x * inv * wf1.x, xf1.y * inv * wf1.y));
  o2[2] = __float22bfloat162_rn(make_float2(xf2.x * inv * wf2.x, xf2.y * inv * wf2.y));
  o2[3] = __float22bfloat162_rn(make_float2(xf3.x * inv * wf3.x, xf3.y * inv * wf3.y));
  *reinterpret_cast<uint4*>(out + int64_t(row) * kH + col) = out_u4;

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(256, 4) void strided_rmsnorm_bf16_generic_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t x_row_stride,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  x = dsa_pdl_acquire_ptr(x);
  const __nv_bfloat16* x_row = x + int64_t(row) * x_row_stride;
  float ss = 0.0f;
  for (int col = tid * 8; col < hidden; col += 256 * 8) {
    const uint4 x_u4 = dsa_load_bf16_u4(x_row + col);
    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      ss += xf.x * xf.x + xf.y * xf.y;
    }
  }
  ss = dsa_warp_sum_f32(ss);
  __shared__ float s_warp[8];
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  float total = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) total += s_warp[w];
  const float inv = rsqrtf(total / float(hidden) + eps);
  __nv_bfloat16* o_row = out + int64_t(row) * hidden;
  for (int col = tid * 8; col < hidden; col += 256 * 8) {
    const uint4 x_u4 = dsa_load_bf16_u4(x_row + col);
    const uint4 w_u4 = *reinterpret_cast<const uint4*>(weight + col);
    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u4);
    uint4 out_u4;
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 wf = __bfloat1622float2(w2[j]);
      o2[j] = __float22bfloat162_rn(make_float2(xf.x * inv * wf.x, xf.y * inv * wf.y));
    }
    *reinterpret_cast<uint4*>(o_row + col) = out_u4;
  }
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(256, 4) void fuse_q_fp8_head_gates_pdl_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ wp_bf16,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ head_gates_out,
    int64_t q_row_stride,
    int64_t wp_row_stride,
    int q_cols,
    int num_heads,
    float gate_scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  q_bf16 = dsa_pdl_acquire_ptr(q_bf16);
  wp_bf16 = dsa_pdl_acquire_ptr(wp_bf16);

  const __nv_bfloat16* q_row = q_bf16 + int64_t(row) * q_row_stride;
  uint8_t* out_row = q_fp8_out + int64_t(row) * q_cols;
  const bool vec_aligned =
      (q_cols % 8 == 0) &&
      ((reinterpret_cast<uintptr_t>(out_row) & 7) == 0);
  if (vec_aligned) {
    for (int col = tid * 8; col < q_cols; col += 256 * 8) {
      const uint4 q_u4 = dsa_load_bf16_u4(q_row + col);
      const auto* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
      const float2 a = __bfloat1622float2(q2[0]);
      const float2 b = __bfloat1622float2(q2[1]);
      const float2 c = __bfloat1622float2(q2[2]);
      const float2 d = __bfloat1622float2(q2[3]);
      const float4 lo = make_float4(
          fminf(fmaxf(a.x, -448.0f), 448.0f),
          fminf(fmaxf(a.y, -448.0f), 448.0f),
          fminf(fmaxf(b.x, -448.0f), 448.0f),
          fminf(fmaxf(b.y, -448.0f), 448.0f));
      const float4 hi = make_float4(
          fminf(fmaxf(c.x, -448.0f), 448.0f),
          fminf(fmaxf(c.y, -448.0f), 448.0f),
          fminf(fmaxf(d.x, -448.0f), 448.0f),
          fminf(fmaxf(d.y, -448.0f), 448.0f));
      const __nv_fp8x4_e4m3 p_lo(lo);
      const __nv_fp8x4_e4m3 p_hi(hi);
      uint2 packed;
      packed.x = static_cast<uint32_t>(p_lo.__x);
      packed.y = static_cast<uint32_t>(p_hi.__x);
      *reinterpret_cast<uint2*>(out_row + col) = packed;
    }
  } else {
    for (int col = tid; col < q_cols; col += 256) {
      const float v = fminf(fmaxf(__bfloat162float(q_row[col]), -448.0f), 448.0f);
      out_row[col] = __nv_fp8_e4m3(v).__x;
    }
  }

  const __nv_bfloat16* wp_row = wp_bf16 + int64_t(row) * wp_row_stride;
  float* g_row = head_gates_out + int64_t(row) * num_heads;
  for (int h = tid; h < num_heads; h += 256) {
    g_row[h] = __bfloat162float(wp_row[h]) * gate_scale;
  }

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename Kernel, typename... Args>
void launch_dsa_pdl(int batch, int threads, Kernel kernel, Args... args) {
  if (batch <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int cc_major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(batch, 1, 1);
  cfg.blockDim = dim3(threads, 1, 1);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  if (cc_major >= 9) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

void strided_rmsnorm_bf16_pdl(
    torch::Tensor x, torch::Tensor weight, double eps, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16 &&
              out.dtype() == torch::kBFloat16, "tensors must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && out.dim() == 2, "expected 2D x/out and 1D weight");
  const int64_t batch = x.size(0);
  const int64_t hidden = x.size(1);
  TORCH_CHECK(x.stride(1) == 1 && weight.is_contiguous() && out.is_contiguous(),
              "x must have unit column stride; weight and out must be contiguous");
  TORCH_CHECK(weight.size(0) == hidden && out.size(0) == batch && out.size(1) == hidden,
              "shape mismatch");
  TORCH_CHECK(hidden > 0 && hidden % 8 == 0, "hidden must be positive multiple of 8");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0,
              "weight and out must be 16-byte aligned");
  c10::cuda::CUDAGuard device_guard(x.device());
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (hidden == 1536) {
    launch_dsa_pdl(static_cast<int>(batch), 192, strided_rmsnorm_bf16_1536_pdl_kernel,
                   x_ptr, w_ptr, o_ptr, x.stride(0), static_cast<float>(eps));
  } else {
    launch_dsa_pdl(static_cast<int>(batch), 256, strided_rmsnorm_bf16_generic_pdl_kernel,
                   x_ptr, w_ptr, o_ptr, x.stride(0), static_cast<int>(hidden),
                   static_cast<float>(eps));
  }
}

void fuse_q_fp8_head_gates_pdl(
    torch::Tensor q_bf16, torch::Tensor wp_bf16, double gate_scale,
    torch::Tensor q_fp8_out, torch::Tensor head_gates_out) {
  TORCH_CHECK(q_bf16.is_cuda() && wp_bf16.is_cuda() &&
              q_fp8_out.is_cuda() && head_gates_out.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(q_bf16.dtype() == torch::kBFloat16 && wp_bf16.dtype() == torch::kBFloat16,
              "q_bf16 and wp_bf16 must be bfloat16");
  TORCH_CHECK(q_fp8_out.dtype() == torch::kFloat8_e4m3fn && head_gates_out.dtype() == torch::kFloat32,
              "q_fp8_out must be float8_e4m3fn and head_gates_out must be float32");
  TORCH_CHECK(q_bf16.dim() == 2 && wp_bf16.dim() == 2 && head_gates_out.dim() == 2,
              "expected 2D q_bf16, wp_bf16, head_gates_out");
  const int64_t batch = q_bf16.size(0);
  const int64_t q_cols = q_bf16.size(1);
  const int64_t num_heads = wp_bf16.size(1);
  TORCH_CHECK(wp_bf16.size(0) == batch && head_gates_out.size(0) == batch &&
              head_gates_out.size(1) == num_heads && q_fp8_out.numel() == batch * q_cols,
              "shape mismatch");
  TORCH_CHECK(q_bf16.stride(1) == 1 && wp_bf16.stride(1) == 1 &&
              q_fp8_out.is_contiguous() && head_gates_out.is_contiguous(),
              "inputs must have unit inner stride and outputs must be contiguous");
  c10::cuda::CUDAGuard device_guard(q_bf16.device());
  launch_dsa_pdl(
      static_cast<int>(batch), 256, fuse_q_fp8_head_gates_pdl_kernel,
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(wp_bf16.data_ptr()),
      reinterpret_cast<uint8_t*>(q_fp8_out.data_ptr()),
      head_gates_out.data_ptr<float>(),
      q_bf16.stride(0), wp_bf16.stride(0),
      static_cast<int>(q_cols), static_cast<int>(num_heads),
      static_cast<float>(gate_scale));
}

// ============================================================================
// Prefill helper kernels
//   1. compute_head_gates_bf16 (streaming BF16-read, IEEE-exact FP32 acc)
//   2. quant_strided_q_and_weights (zero-copy strided BF16->FP8 + weights)
//   3. unpack_meta_wire (1-launch rank-major meta_wire unpack)
//   4. transpose_bf16_{thd_to_htd,htd_to_thd}, pack_q_absorb_rope,
//      transpose_sigmoid_mul_bf16, fused_sigmoid_mul_bf16
// ============================================================================

namespace {

__global__ __launch_bounds__(256, 4) void compute_head_gates_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int64_t T,
    int64_t H,
    int64_t G,
    int64_t hidden_stride,
    float scale,
    bool fast_aligned
) {
  constexpr int kTileT = 4;
  constexpr int kTileK = 512;
  constexpr int kHeadsPerWarp = 4;

  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kTileT;
  const int64_t g_base = static_cast<int64_t>(blockIdx.y) * 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t g0 = g_base + warp * kHeadsPerWarp;

  __shared__ float s_x[kTileT][kTileK];

  float acc[kTileT][kHeadsPerWarp];
  #pragma unroll
  for (int r = 0; r < kTileT; ++r) {
    #pragma unroll
    for (int h = 0; h < kHeadsPerWarp; ++h) {
      acc[r][h] = 0.0f;
    }
  }

  for (int64_t k0 = 0; k0 < H; k0 += kTileK) {
    const bool full_tile = fast_aligned && (k0 + kTileK <= H);
    if (full_tile) {
      // Warps 0..3 each stream 1 full 512-BF16 row via 256-bit evict_first loads.
      if (warp < kTileT) {
        const int64_t row = t0 + warp;
        const int col = lane * 16;
        if (row < T) {
          const dsa_u64x4_t v = dsa_ld_256_evict_first(
              hidden + row * hidden_stride + k0 + col);
          const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
          float* dst = &s_x[warp][col];
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            dst[2 * i] = f.x;
            dst[2 * i + 1] = f.y;
          }
        } else {
          float* dst = &s_x[warp][col];
          #pragma unroll
          for (int i = 0; i < 16; ++i) dst[i] = 0.0f;
        }
      }
    } else {
      for (int r = 0; r < kTileT; ++r) {
        const int64_t row = t0 + r;
        #pragma unroll
        for (int c = tid; c < kTileK; c += 256) {
          const int64_t k = k0 + c;
          s_x[r][c] = (row < T && k < H)
              ? __bfloat162float(hidden[row * hidden_stride + k])
              : 0.0f;
        }
      }
    }
    __syncthreads();

    if (full_tile) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int k_off = j * 128 + lane * 4;
        const float4 x0 = *reinterpret_cast<const float4*>(&s_x[0][k_off]);
        const float4 x1 = *reinterpret_cast<const float4*>(&s_x[1][k_off]);
        const float4 x2 = *reinterpret_cast<const float4*>(&s_x[2][k_off]);
        const float4 x3 = *reinterpret_cast<const float4*>(&s_x[3][k_off]);
        #pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          const int64_t g = g0 + h;
          if (g < G) {
            const float4 w = __ldg(reinterpret_cast<const float4*>(
                weight + g * H + k0 + k_off));
            acc[0][h] = __fmaf_rn(x0.x, w.x, acc[0][h]);
            acc[0][h] = __fmaf_rn(x0.y, w.y, acc[0][h]);
            acc[0][h] = __fmaf_rn(x0.z, w.z, acc[0][h]);
            acc[0][h] = __fmaf_rn(x0.w, w.w, acc[0][h]);

            acc[1][h] = __fmaf_rn(x1.x, w.x, acc[1][h]);
            acc[1][h] = __fmaf_rn(x1.y, w.y, acc[1][h]);
            acc[1][h] = __fmaf_rn(x1.z, w.z, acc[1][h]);
            acc[1][h] = __fmaf_rn(x1.w, w.w, acc[1][h]);

            acc[2][h] = __fmaf_rn(x2.x, w.x, acc[2][h]);
            acc[2][h] = __fmaf_rn(x2.y, w.y, acc[2][h]);
            acc[2][h] = __fmaf_rn(x2.z, w.z, acc[2][h]);
            acc[2][h] = __fmaf_rn(x2.w, w.w, acc[2][h]);

            acc[3][h] = __fmaf_rn(x3.x, w.x, acc[3][h]);
            acc[3][h] = __fmaf_rn(x3.y, w.y, acc[3][h]);
            acc[3][h] = __fmaf_rn(x3.z, w.z, acc[3][h]);
            acc[3][h] = __fmaf_rn(x3.w, w.w, acc[3][h]);
          }
        }
      }
    } else {
      for (int c = lane; c < kTileK; c += 32) {
        const int64_t k = k0 + c;
        if (k < H) {
          const float x0 = s_x[0][c];
          const float x1 = s_x[1][c];
          const float x2 = s_x[2][c];
          const float x3 = s_x[3][c];
          #pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
            const int64_t g = g0 + h;
            if (g < G) {
              const float w = __ldg(weight + g * H + k);
              acc[0][h] = __fmaf_rn(x0, w, acc[0][h]);
              acc[1][h] = __fmaf_rn(x1, w, acc[1][h]);
              acc[2][h] = __fmaf_rn(x2, w, acc[2][h]);
              acc[3][h] = __fmaf_rn(x3, w, acc[3][h]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < kTileT; ++r) {
    const int64_t row = t0 + r;
    if (row < T) {
      #pragma unroll
      for (int h = 0; h < kHeadsPerWarp; ++h) {
        const int64_t g = g0 + h;
        if (g < G) {
          const float sum = dsa_warp_sum_f32(acc[r][h]);
          if (lane == 0) {
            out[row * G + g] = __fmul_rn(sum, scale);
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void quant_strided_q_and_weights_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const float* __restrict__ head_gates,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ weights_out,
    int64_t T,
    int64_t H,
    int64_t q_stride_t,
    int64_t gates_stride_t
) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y) * 32 + (tid >> 3);
  if (h >= H) return;
  const int sub_lane = tid & 7;  // 8 lanes * 16 BF16 = 128 elements/head

  const __nv_bfloat16* src = q_bf16 + t * q_stride_t + h * 128 + sub_lane * 16;
  dsa_u64x4_t raw;
  if ((reinterpret_cast<uintptr_t>(src) & 31u) == 0u) {
    raw = dsa_ld_256_evict_first(src);
  } else {
    uint4* dst_u4 = reinterpret_cast<uint4*>(&raw);
    dst_u4[0] = dsa_load_bf16_u4(src);
    dst_u4[1] = dsa_load_bf16_u4(src + 8);
  }

  const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float f[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 v = __bfloat1622float2(b2[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
    amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

  constexpr float kFp8SafeMax = 448.0f;
  constexpr float kFp8SafeMaxInv = 1.0f / 448.0f;
  constexpr float kFp8MinNormal = 1.52587890625e-5f;
  const float amax_clamped = fmaxf(amax, kFp8MinNormal);
  const float scale = fmaxf(__fmul_rn(amax_clamped, kFp8SafeMaxInv), 1e-12f);
  uint4 packed;
  uint32_t* p32 = reinterpret_cast<uint32_t*>(&packed);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 q4 = make_float4(
        fminf(fmaxf(__fdiv_rn(f[4 * i + 0], scale), -kFp8SafeMax), kFp8SafeMax),
        fminf(fmaxf(__fdiv_rn(f[4 * i + 1], scale), -kFp8SafeMax), kFp8SafeMax),
        fminf(fmaxf(__fdiv_rn(f[4 * i + 2], scale), -kFp8SafeMax), kFp8SafeMax),
        fminf(fmaxf(__fdiv_rn(f[4 * i + 3], scale), -kFp8SafeMax), kFp8SafeMax));
    const __nv_fp8x4_e4m3 fp8_4(q4);
    p32[i] = static_cast<uint32_t>(fp8_4.__x);
  }

  uint8_t* dst = q_fp8_out + (t * H + h) * 128 + sub_lane * 16;
  __stcs(reinterpret_cast<uint4*>(dst), packed);

  if (sub_lane == 0) {
    weights_out[t * H + h] = __fmul_rn(head_gates[t * gates_stride_t + h], scale);
  }
}

__global__ __launch_bounds__(256, 4) void unpack_meta_wire_kernel(
    const uint8_t* __restrict__ meta_wire,
    uint8_t* __restrict__ ids_out,
    uint8_t* __restrict__ weights_out,
    uint8_t* __restrict__ sf_out,
    int64_t ids_bytes_per_rank,
    int64_t weights_bytes_per_rank,
    int64_t sf_bytes_per_rank,
    int64_t rank_stride_bytes
) {
  const int64_t rank = static_cast<int64_t>(blockIdx.y);
  const int field = static_cast<int>(blockIdx.z);
  const uint8_t* rank_src = meta_wire + rank * rank_stride_bytes;
  const uint8_t* src;
  uint8_t* dst;
  int64_t nbytes;
  if (field == 0) {
    src = rank_src;
    dst = ids_out + rank * ids_bytes_per_rank;
    nbytes = ids_bytes_per_rank;
  } else if (field == 1) {
    src = rank_src + ids_bytes_per_rank;
    dst = weights_out + rank * weights_bytes_per_rank;
    nbytes = weights_bytes_per_rank;
  } else {
    src = rank_src + ids_bytes_per_rank + weights_bytes_per_rank;
    dst = sf_out + rank * sf_bytes_per_rank;
    nbytes = sf_bytes_per_rank;
  }

  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
      ((nbytes & 15) == 0)) {
    const int64_t n_u4 = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = gid; i < n_u4; i += stride) {
      __stcs(d4 + i, __ldcs(s4 + i));
    }
  } else if (((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) &&
             ((nbytes & 3) == 0)) {
    const int64_t n_u32 = nbytes >> 2;
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = gid; i < n_u32; i += stride) {
      d32[i] = s32[i];
    }
  } else {
    for (int64_t i = gid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
  }
}

__device__ __forceinline__ void dsa_copy_bf16_vec_warp(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t D,
    int lane
) {
  if (((D & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(src) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u)) {
    const int64_t n16 = D >> 4;
    for (int64_t i = lane; i < n16; i += 32) {
      dsa_st_256_cs(dst + (i << 4), dsa_ld_256_evict_first(src + (i << 4)));
    }
  } else if (((D & 7) == 0) &&
             ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const int64_t n8 = D >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = lane; i < n8; i += 32) {
      __stcs(d4 + i, __ldcs(s4 + i));
    }
  } else {
    for (int64_t i = lane; i < D; i += 32) {
      dst[i] = src[i];
    }
  }
}

__global__ __launch_bounds__(256, 4) void transpose_bf16_thd_to_htd_kernel(
    const __nv_bfloat16* __restrict__ x_thd,
    __nv_bfloat16* __restrict__ out_htd,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t stride_t,
    int64_t stride_h
) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (pair >= T * H) return;
  const int lane = threadIdx.x & 31;
  const int64_t t = pair / H;
  const int64_t h = pair - t * H;
  const __nv_bfloat16* src = x_thd + t * stride_t + h * stride_h;
  __nv_bfloat16* dst = out_htd + (h * T + t) * D;
  dsa_copy_bf16_vec_warp(src, dst, D, lane);
}

__global__ __launch_bounds__(256, 4) void transpose_bf16_htd_to_thd_kernel(
    const __nv_bfloat16* __restrict__ x_htd,
    __nv_bfloat16* __restrict__ out_thd,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t out_stride_t,
    int64_t out_stride_h
) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (pair >= T * H) return;
  const int lane = threadIdx.x & 31;
  const int64_t t = pair / H;
  const int64_t h = pair - t * H;
  const __nv_bfloat16* src = x_htd + (h * T + t) * D;
  __nv_bfloat16* dst = out_thd + t * out_stride_t + h * out_stride_h;
  dsa_copy_bf16_vec_warp(src, dst, D, lane);
}

__global__ __launch_bounds__(256, 4) void pack_q_absorb_rope_kernel(
    const __nv_bfloat16* __restrict__ q_abs_htd,
    const __nv_bfloat16* __restrict__ q_pe_thd,
    __nv_bfloat16* __restrict__ q_out_thd,
    int64_t T,
    int64_t H,
    int64_t H_pad,
    int64_t lora,
    int64_t rope,
    int64_t pe_stride_t,
    int64_t pe_stride_h
) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (pair >= T * H) return;
  const int lane = threadIdx.x & 31;
  const int64_t t = pair / H;
  const int64_t h = pair - t * H;
  const int64_t width = lora + rope;
  __nv_bfloat16* out_row = q_out_thd + (t * H_pad + h) * width;
  dsa_copy_bf16_vec_warp(q_abs_htd + (h * T + t) * lora, out_row, lora, lane);
  dsa_copy_bf16_vec_warp(q_pe_thd + t * pe_stride_t + h * pe_stride_h, out_row + lora, rope, lane);
}

__global__ __launch_bounds__(256, 4) void transpose_sigmoid_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_htd,
    const __nv_bfloat16* __restrict__ gate_2d,
    __nv_bfloat16* __restrict__ out_2d,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t gate_stride_t,
    int64_t out_stride_t
) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (pair >= T * H) return;
  const int lane = threadIdx.x & 31;
  const int64_t t = pair / H;
  const int64_t h = pair - t * H;
  const __nv_bfloat16* src_x = x_htd + (h * T + t) * D;
  const __nv_bfloat16* src_g = gate_2d + t * gate_stride_t + h * D;
  __nv_bfloat16* dst = out_2d + t * out_stride_t + h * D;

  if (((D & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(src_x) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_g) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u)) {
    const int64_t n16 = D >> 4;
    for (int64_t i = lane; i < n16; i += 32) {
      const dsa_u64x4_t xv = dsa_ld_256_evict_first(src_x + (i << 4));
      const dsa_u64x4_t gv = dsa_ld_256_evict_first(src_g + (i << 4));
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
      dsa_u64x4_t ov;
      auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        const float2 gf = __bfloat1622float2(gp[j]);
        const float s0 = __frcp_rn(1.0f + __expf(-gf.x));
        const float s1 = __frcp_rn(1.0f + __expf(-gf.y));
        op[j] = __float22bfloat162_rn(make_float2(xf.x * s0, xf.y * s1));
      }
      dsa_st_256_cs(dst + (i << 4), ov);
    }
  } else if (((D & 7) == 0) &&
             ((reinterpret_cast<uintptr_t>(src_x) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(src_g) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const int64_t n8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(src_x);
    const uint4* g4 = reinterpret_cast<const uint4*>(src_g);
    uint4* o4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = lane; i < n8; i += 32) {
      const uint4 xv = __ldcs(x4 + i);
      const uint4 gv = __ldcs(g4 + i);
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
      uint4 ov;
      auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        const float2 gf = __bfloat1622float2(gp[j]);
        const float s0 = __frcp_rn(1.0f + __expf(-gf.x));
        const float s1 = __frcp_rn(1.0f + __expf(-gf.y));
        op[j] = __float22bfloat162_rn(make_float2(xf.x * s0, xf.y * s1));
      }
      __stcs(o4 + i, ov);
    }
  } else {
    for (int64_t i = lane; i < D; i += 32) {
      const float xv = __bfloat162float(src_x[i]);
      const float gv = __bfloat162float(src_g[i]);
      dst[i] = __float2bfloat16_rn(xv * __frcp_rn(1.0f + __expf(-gv)));
    }
  }
}

__global__ __launch_bounds__(256, 4) void fused_sigmoid_mul_bf16_vec16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int64_t d_vec16,
    int64_t stride_x,
    int64_t stride_g,
    int64_t stride_o
) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_vec = rows * d_vec16;
  if (idx >= total_vec) return;
  const int64_t row = idx / d_vec16;
  const int64_t col = (idx - row * d_vec16) << 4;
  const dsa_u64x4_t xv = dsa_ld_256_evict_first(x + row * stride_x + col);
  const dsa_u64x4_t gv = dsa_ld_256_evict_first(gate + row * stride_g + col);
  const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
  dsa_u64x4_t ov;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 xf = __bfloat1622float2(xp[i]);
    const float2 gf = __bfloat1622float2(gp[i]);
    const float s0 = __frcp_rn(1.0f + __expf(-gf.x));
    const float s1 = __frcp_rn(1.0f + __expf(-gf.y));
    op[i] = __float22bfloat162_rn(make_float2(xf.x * s0, xf.y * s1));
  }
  dsa_st_256_cs(out + row * stride_o + col, ov);
}

__global__ __launch_bounds__(256, 4) void fused_sigmoid_mul_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int64_t d_vec8,
    int64_t stride_x,
    int64_t stride_g,
    int64_t stride_o
) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_vec = rows * d_vec8;
  if (idx >= total_vec) return;
  const int64_t row = idx / d_vec8;
  const int64_t col = (idx - row * d_vec8) << 3;
  const uint4 xv = __ldcs(reinterpret_cast<const uint4*>(x + row * stride_x + col));
  const uint4 gv = __ldcs(reinterpret_cast<const uint4*>(gate + row * stride_g + col));
  const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
  uint4 ov;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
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

__global__ __launch_bounds__(256, 4) void fused_sigmoid_mul_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int64_t D,
    int64_t stride_x,
    int64_t stride_g,
    int64_t stride_o
) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * D) return;
  const int64_t row = idx / D;
  const int64_t col = idx - row * D;
  const float xv = __bfloat162float(x[row * stride_x + col]);
  const float gv = __bfloat162float(gate[row * stride_g + col]);
  out[row * stride_o + col] = __float2bfloat16_rn(xv * __frcp_rn(1.0f + __expf(-gv)));
}

}  // namespace

void compute_head_gates_bf16(
    torch::Tensor hidden_bf16,
    torch::Tensor weight_fp32,
    double scale,
    torch::Tensor out_fp32
) {
  TORCH_CHECK(hidden_bf16.is_cuda() && weight_fp32.is_cuda() && out_fp32.is_cuda(),
              "compute_head_gates_bf16 requires CUDA tensors");
  TORCH_CHECK(hidden_bf16.dtype() == torch::kBFloat16 &&
              weight_fp32.dtype() == torch::kFloat32 &&
              out_fp32.dtype() == torch::kFloat32,
              "compute_head_gates_bf16 expects BF16 hidden, FP32 weight, FP32 out");
  TORCH_CHECK(hidden_bf16.dim() == 2 && weight_fp32.dim() == 2 && out_fp32.dim() == 2,
              "compute_head_gates_bf16 expects 2D tensors");
  TORCH_CHECK(hidden_bf16.stride(1) == 1 && weight_fp32.is_contiguous() && out_fp32.is_contiguous(),
              "hidden must have unit inner stride; weight and out must be contiguous");
  const int64_t T = hidden_bf16.size(0);
  const int64_t H = hidden_bf16.size(1);
  const int64_t G = weight_fp32.size(0);
  TORCH_CHECK(weight_fp32.size(1) == H && out_fp32.size(0) == T && out_fp32.size(1) == G,
              "compute_head_gates_bf16 shape mismatch");
  if (T == 0 || G == 0) return;

  c10::cuda::CUDAGuard device_guard(hidden_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* hp = reinterpret_cast<const __nv_bfloat16*>(hidden_bf16.data_ptr());
  const float* wp = weight_fp32.data_ptr<float>();
  const bool fast_aligned =
      ((H & 15) == 0) &&
      ((hidden_bf16.stride(0) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(hp) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u);
  const dim3 grid(
      static_cast<unsigned int>((T + 3) / 4),
      static_cast<unsigned int>((G + 31) / 32));
  compute_head_gates_bf16_kernel<<<grid, 256, 0, stream>>>(
      hp, wp, out_fp32.data_ptr<float>(),
      T, H, G, hidden_bf16.stride(0), static_cast<float>(scale), fast_aligned);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quant_strided_q_and_weights(
    torch::Tensor q_bf16,
    torch::Tensor head_gates,
    torch::Tensor q_fp8_out,
    torch::Tensor weights_out
) {
  TORCH_CHECK(q_bf16.is_cuda() && head_gates.is_cuda() &&
              q_fp8_out.is_cuda() && weights_out.is_cuda(),
              "quant_strided_q_and_weights requires CUDA tensors");
  TORCH_CHECK(q_bf16.dtype() == torch::kBFloat16 &&
              head_gates.dtype() == torch::kFloat32 &&
              q_fp8_out.dtype() == torch::kFloat8_e4m3fn &&
              weights_out.dtype() == torch::kFloat32,
              "quant_strided_q_and_weights dtype mismatch");
  TORCH_CHECK(q_bf16.dim() == 3 && q_bf16.size(2) == 128 &&
              q_bf16.stride(2) == 1 && q_bf16.stride(1) == 128,
              "q_bf16 must be [T, H, 128] with strides (*, 128, 1)");
  const int64_t T = q_bf16.size(0);
  const int64_t H = q_bf16.size(1);
  TORCH_CHECK(head_gates.dim() == 2 && head_gates.size(0) == T &&
              head_gates.size(1) == H && head_gates.stride(1) == 1,
              "head_gates must be [T, H] with unit inner stride");
  TORCH_CHECK(q_fp8_out.is_contiguous() && q_fp8_out.dim() == 3 &&
              q_fp8_out.size(0) == T && q_fp8_out.size(1) == H && q_fp8_out.size(2) == 128,
              "q_fp8_out must be contiguous [T, H, 128]");
  TORCH_CHECK(weights_out.is_contiguous() && weights_out.dim() == 2 &&
              weights_out.size(0) == T && weights_out.size(1) == H,
              "weights_out must be contiguous [T, H]");
  if (T == 0 || H == 0) return;

  c10::cuda::CUDAGuard device_guard(q_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(
      static_cast<unsigned int>(T),
      static_cast<unsigned int>((H + 31) / 32));
  quant_strided_q_and_weights_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      head_gates.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(q_fp8_out.data_ptr()),
      weights_out.data_ptr<float>(),
      T, H, q_bf16.stride(0), head_gates.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_meta_wire(
    torch::Tensor meta_wire,
    int64_t count,
    torch::Tensor sf_out,
    torch::Tensor ids_out,
    torch::Tensor weights_out
) {
  TORCH_CHECK(meta_wire.is_cuda() && sf_out.is_cuda() &&
              ids_out.is_cuda() && weights_out.is_cuda(),
              "unpack_meta_wire requires CUDA tensors");
  TORCH_CHECK(meta_wire.dtype() == torch::kUInt8 && meta_wire.is_contiguous(),
              "meta_wire must be contiguous uint8");
  TORCH_CHECK(sf_out.dtype() == torch::kUInt8 && sf_out.is_contiguous() && sf_out.dim() == 2,
              "sf_out must be contiguous 2D uint8");
  TORCH_CHECK(ids_out.dtype() == torch::kInt32 && ids_out.is_contiguous() && ids_out.dim() == 2,
              "ids_out must be contiguous 2D int32");
  TORCH_CHECK(weights_out.dtype() == torch::kFloat32 && weights_out.is_contiguous() &&
              weights_out.dim() == 2, "weights_out must be contiguous 2D float32");
  TORCH_CHECK(count > 0, "count must be positive");
  const int64_t total_rows = ids_out.size(0);
  TORCH_CHECK(total_rows % count == 0 && sf_out.size(0) == total_rows &&
              weights_out.size(0) == total_rows, "row count mismatch");
  const int64_t tp = total_rows / count;
  const int64_t k = ids_out.size(1);
  TORCH_CHECK(weights_out.size(1) == k, "ids_out and weights_out k mismatch");
  const int64_t ids_b = count * (4 * k);
  const int64_t weights_b = count * (4 * k);
  const int64_t sf_b = count * sf_out.size(1);
  const int64_t rank_b = ids_b + weights_b + sf_b;
  TORCH_CHECK(meta_wire.numel() == tp * rank_b, "meta_wire byte size mismatch");
  if (tp == 0 || rank_b == 0) return;

  c10::cuda::CUDAGuard device_guard(meta_wire.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t max_b = std::max(ids_b, std::max(weights_b, sf_b));
  const int64_t work_items = (max_b + 15) / 16;
  const int64_t blocks_x = std::min<int64_t>(std::max<int64_t>(1, (work_items + 255) / 256), 1024);
  const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(tp), 3u);
  unpack_meta_wire_kernel<<<grid, 256, 0, stream>>>(
      meta_wire.data_ptr<uint8_t>(),
      reinterpret_cast<uint8_t*>(ids_out.data_ptr()),
      reinterpret_cast<uint8_t*>(weights_out.data_ptr()),
      sf_out.data_ptr<uint8_t>(),
      ids_b, weights_b, sf_b, rank_b);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void transpose_bf16_thd_to_htd(torch::Tensor x_thd, torch::Tensor out_htd) {
  TORCH_CHECK(x_thd.is_cuda() && out_htd.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(x_thd.dtype() == torch::kBFloat16 && out_htd.dtype() == torch::kBFloat16,
              "tensors must be bfloat16");
  TORCH_CHECK(x_thd.dim() == 3 && out_htd.dim() == 3, "expected 3D tensors");
  TORCH_CHECK(x_thd.stride(2) == 1 && out_htd.is_contiguous(),
              "x_thd must have unit inner stride and out_htd must be contiguous");
  const int64_t T = x_thd.size(0);
  const int64_t H = x_thd.size(1);
  const int64_t D = x_thd.size(2);
  TORCH_CHECK(out_htd.size(0) == H && out_htd.size(1) == T && out_htd.size(2) == D,
              "shape mismatch");
  if (T == 0 || H == 0 || D == 0) return;
  c10::cuda::CUDAGuard device_guard(x_thd.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks = (T * H + 7) / 8;
  transpose_bf16_thd_to_htd_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_thd.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_htd.data_ptr()),
      T, H, D, x_thd.stride(0), x_thd.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void transpose_bf16_htd_to_thd(torch::Tensor x_htd, torch::Tensor out_thd) {
  TORCH_CHECK(x_htd.is_cuda() && out_thd.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(x_htd.dtype() == torch::kBFloat16 && out_thd.dtype() == torch::kBFloat16,
              "tensors must be bfloat16");
  TORCH_CHECK(x_htd.dim() == 3 && out_thd.dim() == 3, "expected 3D tensors");
  TORCH_CHECK(x_htd.is_contiguous() && out_thd.stride(2) == 1,
              "x_htd must be contiguous and out_thd must have unit inner stride");
  const int64_t H = x_htd.size(0);
  const int64_t T = x_htd.size(1);
  const int64_t D = x_htd.size(2);
  TORCH_CHECK(out_thd.size(0) == T && out_thd.size(1) == H && out_thd.size(2) == D,
              "shape mismatch");
  if (T == 0 || H == 0 || D == 0) return;
  c10::cuda::CUDAGuard device_guard(x_htd.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks = (T * H + 7) / 8;
  transpose_bf16_htd_to_thd_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_htd.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_thd.data_ptr()),
      T, H, D, out_thd.stride(0), out_thd.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_q_absorb_rope(
    torch::Tensor q_abs_htd,
    torch::Tensor q_pe_thd,
    torch::Tensor q_out_thd
) {
  TORCH_CHECK(q_abs_htd.is_cuda() && q_pe_thd.is_cuda() && q_out_thd.is_cuda(),
              "tensors must be CUDA");
  TORCH_CHECK(q_abs_htd.dtype() == torch::kBFloat16 &&
              q_pe_thd.dtype() == torch::kBFloat16 &&
              q_out_thd.dtype() == torch::kBFloat16, "tensors must be bfloat16");
  TORCH_CHECK(q_abs_htd.dim() == 3 && q_pe_thd.dim() == 3 && q_out_thd.dim() == 3,
              "expected 3D tensors");
  TORCH_CHECK(q_abs_htd.is_contiguous() && q_pe_thd.stride(2) == 1 && q_out_thd.is_contiguous(),
              "q_abs_htd and q_out_thd must be contiguous; q_pe_thd must have unit inner stride");
  const int64_t H = q_abs_htd.size(0);
  const int64_t T = q_abs_htd.size(1);
  const int64_t lora = q_abs_htd.size(2);
  const int64_t rope = q_pe_thd.size(2);
  const int64_t H_pad = q_out_thd.size(1);
  TORCH_CHECK(q_pe_thd.size(0) == T && q_pe_thd.size(1) == H &&
              q_out_thd.size(0) == T && H_pad >= H && q_out_thd.size(2) == lora + rope,
              "pack_q_absorb_rope shape mismatch");
  if (T == 0 || H == 0) return;
  c10::cuda::CUDAGuard device_guard(q_abs_htd.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks = (T * H + 7) / 8;
  pack_q_absorb_rope_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_abs_htd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_pe_thd.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(q_out_thd.data_ptr()),
      T, H, H_pad, lora, rope, q_pe_thd.stride(0), q_pe_thd.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void transpose_sigmoid_mul_bf16(
    torch::Tensor x_htd,
    torch::Tensor gate_2d,
    torch::Tensor out_2d
) {
  TORCH_CHECK(x_htd.is_cuda() && gate_2d.is_cuda() && out_2d.is_cuda(),
              "tensors must be CUDA");
  TORCH_CHECK(x_htd.dtype() == torch::kBFloat16 &&
              gate_2d.dtype() == torch::kBFloat16 &&
              out_2d.dtype() == torch::kBFloat16, "tensors must be bfloat16");
  TORCH_CHECK(x_htd.dim() == 3 && gate_2d.dim() == 2 && out_2d.dim() == 2,
              "expected 3D x_htd and 2D gate_2d/out_2d");
  TORCH_CHECK(x_htd.is_contiguous() && gate_2d.stride(1) == 1 && out_2d.stride(1) == 1,
              "x_htd must be contiguous; gate_2d and out_2d must have unit inner stride");
  const int64_t H = x_htd.size(0);
  const int64_t T = x_htd.size(1);
  const int64_t D = x_htd.size(2);
  TORCH_CHECK(gate_2d.size(0) == T && gate_2d.size(1) == H * D &&
              out_2d.size(0) == T && out_2d.size(1) == H * D,
              "transpose_sigmoid_mul_bf16 shape mismatch");
  if (T == 0 || H == 0 || D == 0) return;
  c10::cuda::CUDAGuard device_guard(x_htd.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks = (T * H + 7) / 8;
  transpose_sigmoid_mul_bf16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_htd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gate_2d.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_2d.data_ptr()),
      T, H, D, gate_2d.stride(0), out_2d.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_sigmoid_mul_bf16(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor out
) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda() && out.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && gate.dtype() == torch::kBFloat16 &&
              out.dtype() == torch::kBFloat16, "tensors must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && gate.dim() == 2 && out.dim() == 2, "expected 2D tensors");
  TORCH_CHECK(x.stride(1) == 1 && gate.stride(1) == 1 && out.stride(1) == 1,
              "tensors must have unit inner stride");
  const int64_t rows = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK(gate.size(0) == rows && gate.size(1) == D &&
              out.size(0) == rows && out.size(1) == D, "shape mismatch");
  if (rows == 0 || D == 0) return;

  c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int64_t sx = x.stride(0);
  const int64_t sg = gate.stride(0);
  const int64_t so = out.stride(0);

  const bool can_vec16 =
      ((D & 15) == 0) && ((sx & 15) == 0) && ((sg & 15) == 0) && ((so & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gp) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(op) & 31u) == 0u);
  const bool can_vec8 =
      ((D & 7) == 0) && ((sx & 7) == 0) && ((sg & 7) == 0) && ((so & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(op) & 15u) == 0u);

  if (can_vec16) {
    const int64_t d_v16 = D >> 4;
    const int64_t blocks = (rows * d_v16 + 255) / 256;
    fused_sigmoid_mul_bf16_vec16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        xp, gp, op, rows, d_v16, sx, sg, so);
  } else if (can_vec8) {
    const int64_t d_v8 = D >> 3;
    const int64_t blocks = (rows * d_v8 + 255) / 256;
    fused_sigmoid_mul_bf16_vec8_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        xp, gp, op, rows, d_v8, sx, sg, so);
  } else {
    const int64_t blocks = (rows * D + 255) / 256;
    fused_sigmoid_mul_bf16_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        xp, gp, op, rows, D, sx, sg, so);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fast_topk_2048_out", torch::wrap_pybind_function(fast_topk_2048_out),
        pybind11::arg("score"), pybind11::arg("lengths"), pybind11::arg("indices"),
        pybind11::arg("num_valid_tokens") = c10::nullopt,
        pybind11::arg("row_starts") = c10::nullopt);
  m.def("fast_topk_2048_transform_out", torch::wrap_pybind_function(fast_topk_2048_transform_out),
        pybind11::arg("score"), pybind11::arg("lengths"), pybind11::arg("primary_page_table"),
        pybind11::arg("physical_token_ids"), pybind11::arg("selected_lengths"), pybind11::arg("page_size"),
        pybind11::arg("num_valid_tokens") = c10::nullopt, pybind11::arg("clamp_long_indices") = true,
        pybind11::arg("safe_empty") = true);
  m.def("strided_rmsnorm_bf16_pdl", torch::wrap_pybind_function(strided_rmsnorm_bf16_pdl),
        pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("eps"), pybind11::arg("out"));
  m.def("fuse_q_fp8_head_gates_pdl", torch::wrap_pybind_function(fuse_q_fp8_head_gates_pdl),
        pybind11::arg("q_bf16"), pybind11::arg("wp_bf16"), pybind11::arg("gate_scale"),
        pybind11::arg("q_fp8_out"), pybind11::arg("head_gates_out"));
  m.def("compute_head_gates_bf16", torch::wrap_pybind_function(compute_head_gates_bf16),
        pybind11::arg("hidden_bf16"), pybind11::arg("weight_fp32"),
        pybind11::arg("scale"), pybind11::arg("out_fp32"));
  m.def("quant_strided_q_and_weights", torch::wrap_pybind_function(quant_strided_q_and_weights),
        pybind11::arg("q_bf16"), pybind11::arg("head_gates"),
        pybind11::arg("q_fp8_out"), pybind11::arg("weights_out"));
  m.def("unpack_meta_wire", torch::wrap_pybind_function(unpack_meta_wire),
        pybind11::arg("meta_wire"), pybind11::arg("count"),
        pybind11::arg("sf_out"), pybind11::arg("ids_out"), pybind11::arg("weights_out"));
  m.def("transpose_bf16_thd_to_htd", torch::wrap_pybind_function(transpose_bf16_thd_to_htd),
        pybind11::arg("x_thd"), pybind11::arg("out_htd"));
  m.def("transpose_bf16_htd_to_thd", torch::wrap_pybind_function(transpose_bf16_htd_to_thd),
        pybind11::arg("x_htd"), pybind11::arg("out_thd"));
  m.def("pack_q_absorb_rope", torch::wrap_pybind_function(pack_q_absorb_rope),
        pybind11::arg("q_abs_htd"), pybind11::arg("q_pe_thd"), pybind11::arg("q_out_thd"));
  m.def("transpose_sigmoid_mul_bf16", torch::wrap_pybind_function(transpose_sigmoid_mul_bf16),
        pybind11::arg("x_htd"), pybind11::arg("gate_2d"), pybind11::arg("out_2d"));
  m.def("fused_sigmoid_mul_bf16", torch::wrap_pybind_function(fused_sigmoid_mul_bf16),
        pybind11::arg("x"), pybind11::arg("gate"), pybind11::arg("out"));
}
