// Peer addresses refer to dedicated staging buffers imported during initialization.
// One workspace serves one ordered stream of collectives on every participant.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using Tensor = at::Tensor;
using Key = unsigned long long;
using Bf16 = __nv_bfloat16;
constexpr int Ranks = 8;
constexpr int Threads = 256;
constexpr int MaxWidth = 2048;

// A CTA owns both generations of its chunk, irrespective of the current grid.
struct alignas(128) Flags { Key from[Ranks]; };
struct CtaHeader {
  alignas(128) Key step;
  Flags ready[2], consumed[2];
};

struct Group {
  CtaHeader* peer[Ranks];
  int rank, size, max_ctas;
  size_t payload_offset, source_bytes;

  __device__ char* payload(int dst, int src, Key step) const {
    size_t chunk = (step & 1) * max_ctas + blockIdx.x;
    return reinterpret_cast<char*>(peer[dst]) + payload_offset
           + (chunk * size + src) * source_bytes;
  }
};

__device__ __forceinline__ void wait_for(Key* address, Key expected) {
  Key value;
  do {
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  } while (value != expected);
}

__device__ __forceinline__ void publish(Key* address, Key value) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(address), "l"(value) : "memory");
}

__global__ void initialize(CtaHeader* combine, CtaHeader* topk) {
  int lane = threadIdx.x, slot = lane / Ranks;
  CtaHeader& hdr = (blockIdx.y ? topk : combine)[blockIdx.x];
  if (!lane) hdr.step = ~Key(0);
  hdr.ready[slot].from[lane % Ranks] = Key(slot) - 2;
  hdr.consumed[slot].from[lane % Ranks] = Key(slot) - 2;
}

__device__ Key acquire_slot(const Group& g, Key& shared_step) {
  if (g.size == 1) return 0;
  CtaHeader& local = g.peer[g.rank][blockIdx.x];
  int peer = threadIdx.x;
  if (!peer) shared_step = ++local.step;
  __syncthreads();
  Key step = shared_step;
  if (peer < g.size && peer != g.rank)
    wait_for(&local.consumed[step & 1].from[peer], step - 2);
  __syncthreads();
  return step;
}

__device__ void exchange_ready(const Group& g, Key step) {
  // Join all payload writers before any publisher releases its flag. The
  // second barrier hands each peer thread's acquire to every reader.
  __syncthreads();
  if (g.size == 1) return;
  int peer = threadIdx.x, slot = step & 1;
  if (peer < g.size && peer != g.rank) {
    __threadfence_system();
    publish(&g.peer[peer][blockIdx.x].ready[slot].from[g.rank], step);
    wait_for(&g.peer[g.rank][blockIdx.x].ready[slot].from[peer], step);
  }
  __syncthreads();
}

__device__ void release_slot(const Group& g, Key step) {
  __syncthreads();
  int peer = threadIdx.x;
  if (peer < g.size && peer != g.rank)
    publish(&g.peer[peer][blockIdx.x].consumed[step & 1].from[g.rank], step);
}

struct Partials {
  const Bf16* out;
  const float* lse;
  const bool* holders;
  int batch, heads, dim;  // heads per destination
  int64_t ob, oh, od, lb, lh, mg, mb;
  size_t value_bytes;

  __device__ bool present(int rank, int b) const {
    return !holders || holders[rank * mg + b * mb];
  }

  __device__ Bf16* values(const Group& g, int dst, int src, Key step) const {
    return reinterpret_cast<Bf16*>(g.payload(dst, src, step));
  }
  __device__ float* lses(const Group& g, int dst, int src, Key step) const {
    return reinterpret_cast<float*>(g.payload(dst, src, step) + value_bytes);
  }
};

__device__ bool aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

// One warp per head, adjacent lanes transfer adjacent 16-byte packets.
__device__ void push_row(const Group& g, const Partials& p, int dst, Key step,
                         int row, int chunk_row) {
  int b = row / p.heads;
  if (!p.present(g.rank, b)) return;
  int head = dst * p.heads + row % p.heads;
  int lane = threadIdx.x % 32;
  const Bf16* input = p.out + b * p.ob + head * p.oh;
  Bf16* output = p.values(g, dst, g.rank, step) + size_t(chunk_row) * p.dim;
  if (p.od == 1 && !(p.dim % 8) && aligned16(input) && aligned16(output)) {
    for (int i = lane; i < p.dim / 8; i += 32)
      reinterpret_cast<uint4*>(output)[i] = reinterpret_cast<const uint4*>(input)[i];
  } else {
    for (int64_t i = lane; i < p.dim; i += 32) output[i] = input[i * p.od];
  }
  if (!lane)
    p.lses(g, dst, g.rank, step)[chunk_row] = p.lse[b * p.lb + head * p.lh];
}

__device__ void merge_row(const Group& g, const Partials& p, Bf16* result,
                          Key step, int row, int chunk_row, int tile, int tiles) {
  int lane = threadIdx.x % 32, b = row / p.heads;
  int head = g.rank * p.heads + row % p.heads;
  float lse = -CUDART_INF_F;
  if (lane < g.size && p.present(lane, b)) {
    lse = lane == g.rank ? p.lse[b * p.lb + head * p.lh] : p.lses(g, g.rank, lane, step)[chunk_row];
  }
  if (!isfinite(lse)) lse = -CUDART_INF_F;
  float maximum = lse;
  for (int offset = 4; offset; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  float weight = lse == -CUDART_INF_F ? 0.f : expf(lse - maximum);
  float total = weight;
  for (int offset = 4; offset; offset >>= 1)
    total += __shfl_xor_sync(0xffffffff, total, offset);
  total = __shfl_sync(0xffffffff, total, 0);
  const Bf16* local = p.out + b * p.ob + head * p.oh;
  Bf16* dest = result + size_t(row) * p.dim;
  if (!(p.dim % 8) && p.od == 1 && aligned16(local) && aligned16(dest)) {
    for (int base = tile * 32; base < p.dim / 8; base += tiles * 32) {
      int packet = base + lane;
      float sum[8]{};
      for (int src = 0; src < g.size; ++src) {
        float w = __shfl_sync(0xffffffff, weight, src);
        if (packet < p.dim / 8 && w != 0) {
          const Bf16* values = src == g.rank ? local
              : p.values(g, g.rank, src, step) + size_t(chunk_row) * p.dim;
          uint4 v = reinterpret_cast<const uint4*>(values)[packet];
          #pragma unroll
          for (int i = 0; i < 8; ++i)
            sum[i] += w * __bfloat162float(reinterpret_cast<const Bf16*>(&v)[i]);
        }
      }
      if (packet < p.dim / 8) {
        uint4 v;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          reinterpret_cast<Bf16*>(&v)[i] = __float2bfloat16_rn(total ? sum[i] / total : 0.f);
        reinterpret_cast<uint4*>(dest)[packet] = v;
      }
    }
    return;
  }
  // All lanes participate in shuffles, including the last partial tile.
  for (int64_t base = tile * 32; base < p.dim; base += tiles * 32) {
    int64_t col = base + lane;
    float sum = 0;
    for (int src = 0; src < g.size; ++src) {
      float w = __shfl_sync(0xffffffff, weight, src);
      if (col < p.dim && w != 0) {
        Bf16 v = src == g.rank ? p.out[b * p.ob + head * p.oh + col * p.od]
                               : p.values(g, g.rank, src, step)[size_t(chunk_row) * p.dim + col];
        sum += w * __bfloat162float(v);
      }
    }
    if (col < p.dim)
      result[size_t(row) * p.dim + col] = __float2bfloat16_rn(total ? sum / total : 0.f);
  }
}

__global__ __launch_bounds__(Threads) void combine_rows(Group g, Partials p, Bf16* result) {
  __shared__ Key shared_step;
  Key step = acquire_slot(g, shared_step);
  int rows = p.batch * p.heads;
  int first = int(int64_t(rows) * blockIdx.x / gridDim.x);
  int end = int(int64_t(rows) * (blockIdx.x + 1) / gridDim.x);
  int length = end - first, warp = threadIdx.x / 32;
  // Distribute (destination, row) pairs across all eight warps even at B=1.
  for (int64_t i = warp; i < int64_t(length) * g.size; i += Threads / 32) {
    int dst = i / length, offset = i % length;
    if (dst != g.rank) push_row(g, p, dst, step, first + offset, offset);
  }
  exchange_ready(g, step);
  // Short chunks can assign multiple warps to packets of the same head.
  int parallel_rows = min(length, Threads / 32);
  int first_offset = warp % parallel_rows;
  int tile = warp / parallel_rows, tiles = 1 + (Threads / 32 - 1 - first_offset) / parallel_rows;
  for (int offset = first_offset; offset < length; offset += parallel_rows)
    merge_row(g, p, result, step, first + offset, offset, tile, tiles);
  release_slot(g, step);
}

// Zero is the dead key. Integer classification preserves subnormals and makes
// both NaN signs dead even with a non-default floating-point environment.
__device__ Key pack(float score, int64_t pos, int rank, int size, int interleave) {
  uint32_t bits = __float_as_uint(score);
  uint32_t mag = bits & 0x7fffffffu;
  if (pos < 0 || mag > 0x7f800000u || bits == 0xff800000u) return 0;
  if (!mag) bits = 0;
  uint32_t ordered = bits >> 31 ? ~bits : bits ^ 0x80000000u;
  uint32_t global = (pos / interleave * size + rank) * interleave + pos % interleave;
  return (Key(ordered) << 32) | ~global;
}

template <class Position>
struct Candidates {
  const float* scores;
  const Position* positions;
  const int32_t* total_seqlen;
  int batch, width, k, interleave;
  int64_t sb, sw, pb, pw;

  __device__ Key key(const Group& g, int b, int j) const {
    return pack(scores[b * sb + j * sw], positions[b * pb + j * pw],
                g.rank, g.size, interleave);
  }
};

using Scan = cub::BlockScan<int, Threads>;
template <int Items> using Sort = cub::BlockRadixSort<Key, Threads, Items>;

struct Selection {
  Key local[MaxWidth];  // Reused for compacted winners after threshold selection.
  Key prefix;
  int remaining, done, local_above, local_count;
  union {
    struct {
      int histogram[2048];
      Scan::TempStorage scan;
    } radix;
    Sort<1>::TempStorage sort1;
    Sort<2>::TempStorage sort2;
    Sort<4>::TempStorage sort4;
    Sort<8>::TempStorage sort8;
  } temp;
};
static_assert(sizeof(Selection) + sizeof(Key) <= 48 * 1024, "top-k shared memory");

template <int Items>
__device__ __forceinline__ void select_digit(Selection& s, const Key (&keys)[Items],
                                             Key mask, int shift, int bins) {
  int tid = threadIdx.x;
  int* hist = s.temp.radix.histogram;
  for (int i = tid; i < bins; i += Threads) hist[i] = 0;
  __syncthreads();
  Key target = s.prefix;
  int need = s.remaining;
  #pragma unroll
  for (int i = 0; i < Items; ++i) {
    bool match = keys[i] && (keys[i] & mask) == target;
    unsigned active = __ballot_sync(0xffffffff, match);
    if (match) {
      int digit = (keys[i] >> shift) & (bins - 1);
      unsigned same = __match_any_sync(active, digit);
      if (tid % 32 == __ffs(same) - 1) atomicAdd(&hist[digit], __popc(same));
    }
  }
  __syncthreads();
  int span = bins / Threads, high = bins - 1 - tid * span;
  int mass = 0, before, total;
  for (int i = 0; i < span; ++i) mass += hist[high - i];
  Scan(s.temp.radix.scan).ExclusiveSum(mass, before, total);
  // Only the first digit can have fewer live keys than requested.
  if (total < need) {
    if (!tid) s.done = 1;  // prefix is zero: every live key wins
  } else if (before < need && need <= before + mass) {
    for (int digit = high; ; --digit) {
      int count = hist[digit];
      if (need <= before + count) {
        s.prefix = target | (Key(digit) << shift);
        s.remaining = need - before;
        s.done = s.remaining == count;
        break;
      }
      before += count;
    }
  }
  __syncthreads();
}

template <int Items, class Position>
__device__ void write_sorted(Selection& s, typename Sort<Items>::TempStorage& temp,
                             int n, int size, int interleave, Position* output) {
  Key keys[Items];
  int tid = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < Items; ++i) {
    int j = i * Threads + tid;
    keys[i] = j < n ? s.local[j] : 0;
  }
  Sort<Items>(temp).SortDescendingBlockedToStriped(keys);
  #pragma unroll
  for (int i = 0; i < Items; ++i) {
    int j = i * Threads + tid;
    if (j < n) {
      uint32_t global = ~uint32_t(keys[i]);
      output[j] = (global / interleave / size) * interleave + global % interleave;
    }
  }
}

template <int Items, class Position>
__global__ __launch_bounds__(Threads) void topk_rows(
    Group g, Candidates<Position> c, Position* output, int* counts, bool* holders) {
  __shared__ Selection s;
  __shared__ Key shared_step;
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  for (int b = blockIdx.x; b < c.batch; b += gridDim.x) {
    // Only replicated lengths and global k can keep every peer's ring step aligned.
    if (c.total_seqlen && c.total_seqlen[b] <= c.k) {
      for (int j = tid; j < c.k; j += Threads) {
        output[size_t(b) * c.k + j] = -1;
      }
      if (tid == 0) counts[b] = 0;
      if (tid < g.size) holders[tid * c.batch + b] = false;
      continue;
    }
    Key step = acquire_slot(g, shared_step);
    for (int j = 2 * tid; j < c.width; j += 2 * Threads) {
      Key first = c.key(g, b, j);
      s.local[j] = first;
      bool pair = j + 1 < c.width;
      Key second = pair ? c.key(g, b, j + 1) : 0;
      if (pair) s.local[j + 1] = second;
      for (int dst = 0; dst < g.size; ++dst) {
        if (dst == g.rank) continue;
        Key* dest = reinterpret_cast<Key*>(g.payload(dst, g.rank, step));
        if (pair)
          reinterpret_cast<ulonglong2*>(dest)[j / 2] = make_ulonglong2(first, second);
        else
          dest[j] = first;
      }
    }
    exchange_ready(g, step);

    // Each active warp owns one source throughout selection and counting.
    Key keys[Items];
    const Key* source = warp == g.rank ? s.local : nullptr;
    if (warp < g.size && warp != g.rank)
      source = reinterpret_cast<const Key*>(g.payload(g.rank, warp, step));
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
      int j = i * 32 + lane;
      keys[i] = source && j < c.width ? source[j] : 0;
    }

    if (!tid) {
      s.prefix = c.k ? 0 : ~Key(0);
      s.remaining = c.k;
      s.done = !c.k || c.k >= c.width * g.size;
    }
    __syncthreads();
    constexpr int shifts[] = {53, 42, 32, 24, 16, 8, 0};
    Key mask = 0;
    for (int shift : shifts) {
      if (s.done) break;
      int bins = shift >= 42 ? 2048 : shift == 32 ? 1024 : 256;
      select_digit(s, keys, mask, shift, bins);
      mask |= Key(bins - 1) << shift;
    }
    Key threshold = s.prefix;
    if (warp < g.size) {
      int above = 0, ties = 0;
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        above += keys[i] > threshold;
        ties += keys[i] != 0 && keys[i] == threshold;
      }
      for (int delta = 16; delta; delta >>= 1) {
        above += __shfl_down_sync(0xffffffff, above, delta);
        ties += __shfl_down_sync(0xffffffff, ties, delta);
      }
      if (!lane) {
        int n = above + (s.done ? ties : min(ties, s.remaining));
        holders[warp * c.batch + b] = n != 0;
        if (warp == g.rank) {
          counts[b] = n;
          s.local_count = n;
          s.local_above = above;
        }
      }
    }
    __syncthreads();
    int n = s.local_count;
    if (n) {
      Key mine[MaxWidth / Threads];
      int greater = 0, offset;
      #pragma unroll
      for (int i = 0; i < MaxWidth / Threads; ++i) {
        int j = i * Threads + tid;
        mine[i] = j < c.width ? s.local[j] : 0;
        greater += mine[i] > threshold;
      }
      Scan(s.temp.radix.scan).ExclusiveSum(greater, offset);
      __syncthreads();  // All threads have finished reading the unsorted keys.
      #pragma unroll
      for (int i = 0; i < MaxWidth / Threads; ++i)
        if (mine[i] > threshold) s.local[offset++] = mine[i];
      // Identical full keys are repeated occurrences of one owner's position.
      for (int j = s.local_above + tid; j < n; j += Threads) s.local[j] = threshold;
      __syncthreads();
      Position* row = output + size_t(b) * c.k;
      if (n <= Threads) write_sorted<1>(s, s.temp.sort1, n, g.size, c.interleave, row);
      else if (n <= 2 * Threads) write_sorted<2>(s, s.temp.sort2, n, g.size, c.interleave, row);
      else if (n <= 4 * Threads) write_sorted<4>(s, s.temp.sort4, n, g.size, c.interleave, row);
      else write_sorted<8>(s, s.temp.sort8, n, g.size, c.interleave, row);
    }
    for (int64_t j = n + tid; j < c.k; j += Threads) output[size_t(b) * c.k + j] = -1;
    release_slot(g, step);
  }
}

int device_ctas() {
  int device = c10::cuda::current_device(), sm_count;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  TORCH_CHECK(sm_count > 0, "IPC requires at least one SM");
  return std::min(sm_count, 256);
}

struct Layout {
  int ctas, batch, heads, dim, width, k;
  size_t value_bytes, combine_stride, key_stride, combine_bytes, bytes;

  Layout(int size, int max_batch, int num_heads, int head_dim, int max_width, int max_k)
      : ctas(device_ctas()), batch(max_batch), heads(num_heads), dim(head_dim),
        width(max_width), k(max_k) {
    TORCH_CHECK(size > 0 && size <= Ranks && batch > 0 && batch <= 65535 &&
                heads > 0 && heads % size == 0 && dim > 0 && width >= 0 &&
                width <= MaxWidth && k > 0, "Invalid IPC workspace geometry");
    int64_t rows = int64_t(batch) * (heads / size);
    TORCH_CHECK(rows <= INT_MAX, "Too many combine rows");
    size_t capacity = (rows + ctas - 1) / ctas;
    auto align16 = [](size_t n) { return (n + 15) & ~size_t(15); };
    value_bytes = align16(capacity * dim * sizeof(Bf16));
    combine_stride = value_bytes + align16(capacity * sizeof(float));
    key_stride = align16(width * sizeof(Key));
    size_t headers = 2 * ctas * sizeof(CtaHeader);
    size_t sources = 2 * ctas * size;
    TORCH_CHECK(combine_stride + key_stride <= (INT64_MAX - headers) / sources,
                "IPC workspace exceeds addressable storage");
    combine_bytes = sources * combine_stride;
    bytes = headers + combine_bytes + sources * key_stride;
  }
};

template <class Kernel>
void check_residency(Kernel kernel) {
  int active;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, Threads, 0));
  TORCH_CHECK(active >= 1, "IPC kernel requires at least one resident CTA per SM");
}

template <class Position>
void check_topk_residency() {
  check_residency(topk_rows<1, Position>);
  check_residency(topk_rows<8, Position>);
  check_residency(topk_rows<32, Position>);
  check_residency(topk_rows<64, Position>);
}

// Grid size is capped at layout_.ctas <= SM count with residency >= 1 CTA/SM,
// so normal launches keep every CTA resident without cooperative launch overhead.
template <class Kernel, class... Args>
void launch(Kernel kernel, int blocks, cudaStream_t stream, Args... args) {
  kernel<<<blocks, Threads, 0, stream>>>(args...);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

class Workspace {
 public:
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;

  Workspace(std::vector<Tensor> buffers, int rank, int batch, int heads, int dim, int width, int k)
      : buffers_(std::move(buffers)), device_(at::DeviceType::CUDA, c10::cuda::current_device()),
        layout_(buffers_.size(), batch, heads, dim, width, k) {
    int size = buffers_.size();
    init_layout(rank, size);
    for (int i = 0; i < size; ++i) {
      const auto& t = buffers_[i];
      TORCH_CHECK(t.device() == device_ && t.scalar_type() == at::kByte && t.is_contiguous() &&
                  t.numel() >= int64_t(layout_.bytes) &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(CtaHeader) == 0,
                  "Invalid IPC storage size or alignment");
      combine_.peer[i] = reinterpret_cast<CtaHeader*>(t.data_ptr());
      topk_.peer[i] = combine_.peer[i] + layout_.ctas;
    }
    init_device_state();
    connected_ = true;
  }

  Workspace(int rank, int size, int batch, int heads, int dim, int width, int k)
      : device_(at::DeviceType::CUDA, c10::cuda::current_device()),
        layout_(size, batch, heads, dim, width, k) {
    c10::cuda::CUDAGuard guard(device_);
    init_layout(rank, size);
    check_residency(combine_rows);
    check_topk_residency<int32_t>();
    check_topk_residency<int64_t>();
    C10_CUDA_CHECK(cudaMalloc(&local_ptr_, layout_.bytes));
    try {
      TORCH_CHECK(reinterpret_cast<uintptr_t>(local_ptr_) % alignof(CtaHeader) == 0,
                  "Invalid IPC storage alignment");
      combine_.peer[rank] = reinterpret_cast<CtaHeader*>(local_ptr_);
      topk_.peer[rank] = combine_.peer[rank] + layout_.ctas;
      initialize<<<dim3(layout_.ctas, 2), 2 * Ranks, 0, stream()>>>(
          combine_.peer[rank], topk_.peer[rank]);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      C10_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {
      C10_CUDA_CHECK_WARN(cudaFree(local_ptr_));
      local_ptr_ = nullptr;
      throw;
    }
  }

  pybind11::bytes handle() const {
    TORCH_CHECK(local_ptr_ != nullptr && !disconnected_,
                "IPC handle requires an open native workspace");
    c10::cuda::CUDAGuard guard(device_);
    cudaIpcMemHandle_t h;
    C10_CUDA_CHECK(cudaIpcGetMemHandle(&h, local_ptr_));
    return pybind11::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
  }

  void connect(const std::vector<std::string>& handles) {
    TORCH_CHECK(local_ptr_ != nullptr && !disconnected_,
                "IPC connect requires an open native workspace");
    TORCH_CHECK(!connected_ && int(handles.size()) == combine_.size,
                "IPC connect expects one handle per rank");
    c10::cuda::CUDAGuard guard(device_);
    for (int r = 0; r < combine_.size; ++r) {
      if (r == combine_.rank) continue;
      TORCH_CHECK(!combine_.peer[r] && handles[r].size() == sizeof(cudaIpcMemHandle_t),
                  "Invalid or previously opened IPC handle");
      cudaIpcMemHandle_t h;
      std::memcpy(&h, handles[r].data(), sizeof(h));
      void* ptr = nullptr;
      C10_CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
      combine_.peer[r] = reinterpret_cast<CtaHeader*>(ptr);
      topk_.peer[r] = combine_.peer[r] + layout_.ctas;
      TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % alignof(CtaHeader) == 0,
                  "Invalid peer IPC storage alignment");
    }
    connected_ = true;
  }

  void disconnect() {
    connected_ = false;
    disconnected_ = true;
    if (local_ptr_ != nullptr) {
      c10::cuda::CUDAGuard guard(device_);
      cudaError_t first_err = cudaSuccess;
      for (int r = 0; r < combine_.size; ++r) {
        if (r != combine_.rank && combine_.peer[r] != nullptr) {
          void* ptr = combine_.peer[r];
          combine_.peer[r] = nullptr;
          topk_.peer[r] = nullptr;
          cudaError_t err = cudaIpcCloseMemHandle(ptr);
          if (err != cudaSuccess && first_err == cudaSuccess) first_err = err;
        }
      }
      C10_CUDA_CHECK(first_err);
    } else {
      for (int r = 0; r < combine_.size; ++r) {
        combine_.peer[r] = nullptr;
        topk_.peer[r] = nullptr;
      }
      buffers_.clear();
    }
  }

  ~Workspace() {
    if (local_ptr_ != nullptr) {
      c10::cuda::CUDAGuard guard(device_);
      for (int r = 0; r < combine_.size; ++r) {
        if (r != combine_.rank && combine_.peer[r] != nullptr) {
          C10_CUDA_CHECK_WARN(cudaIpcCloseMemHandle(combine_.peer[r]));
          combine_.peer[r] = nullptr;
          topk_.peer[r] = nullptr;
        }
      }
      C10_CUDA_CHECK_WARN(cudaFree(local_ptr_));
      local_ptr_ = nullptr;
    }
  }

  void combine(const Tensor& out, const Tensor& lse, const std::optional<Tensor>& mask,
               Tensor result) const {
    TORCH_CHECK(!disconnected_ && (combine_.size == 1 || connected_),
                "IPC workspace is not connected");
    c10::cuda::CUDAGuard guard(device_);
    TORCH_CHECK(out.device() == device_ && out.scalar_type() == at::kBFloat16 && out.dim() == 3 &&
                lse.device() == device_ && lse.scalar_type() == at::kFloat &&
                lse.sizes() == out.sizes().slice(0, 2), "Invalid partial attention states");
    auto b = out.size(0), h = out.size(1) / combine_.size, d = out.size(2);
    TORCH_CHECK(b <= layout_.batch && out.size(1) == layout_.heads && d == layout_.dim &&
                result.device() == device_ && result.scalar_type() == at::kBFloat16 &&
                result.is_contiguous() && result.sizes() == at::IntArrayRef({b, h, d}),
                "Invalid combine geometry");
    TORCH_CHECK(!mask || (mask->device() == device_ && mask->scalar_type() == at::kBool &&
                mask->sizes() == at::IntArrayRef({combine_.size, b})), "Invalid presence mask");
    if (!b) return;
    Partials p{reinterpret_cast<const Bf16*>(out.data_ptr()), lse.data_ptr<float>(),
               mask ? mask->data_ptr<bool>() : nullptr, int(b), int(h), int(d),
               out.stride(0), out.stride(1), out.stride(2), lse.stride(0), lse.stride(1),
               mask ? mask->stride(0) : 0, mask ? mask->stride(1) : 0, layout_.value_bytes};
    launch(combine_rows, std::min(int(b * h), layout_.ctas), stream(), combine_, p,
           reinterpret_cast<Bf16*>(result.data_ptr()));
  }

  void topk(const Tensor& scores, const Tensor& positions, int interleave, Tensor output,
            Tensor counts, Tensor holders,
            const std::optional<Tensor>& total_seqlen = std::nullopt) const {
    TORCH_CHECK(!disconnected_ && (topk_.size == 1 || connected_),
                "IPC workspace is not connected");
    c10::cuda::CUDAGuard guard(device_);
    TORCH_CHECK(scores.device() == device_ && scores.scalar_type() == at::kFloat &&
                scores.dim() == 2 && positions.device() == device_ &&
                positions.sizes() == scores.sizes() &&
                (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
                "Invalid local candidates");
    auto b = scores.size(0), width = scores.size(1);
    TORCH_CHECK(!total_seqlen ||
                (total_seqlen->device() == device_ && total_seqlen->scalar_type() == at::kInt &&
                 total_seqlen->is_contiguous() && total_seqlen->sizes() == at::IntArrayRef({b})),
                "total_seqlen must be contiguous int32 [B] on the workspace CUDA device");
    TORCH_CHECK(b <= layout_.batch && width <= layout_.width && interleave > 0 &&
                output.device() == device_ && output.scalar_type() == positions.scalar_type() &&
                output.is_contiguous() && output.dim() == 2 && output.size(0) == b &&
                output.size(1) <= layout_.k &&
                counts.device() == device_ && counts.scalar_type() == at::kInt &&
                counts.is_contiguous() && counts.sizes() == at::IntArrayRef({b}) &&
                holders.device() == device_ && holders.scalar_type() == at::kBool &&
                holders.is_contiguous() && holders.sizes() == at::IntArrayRef({topk_.size, b}),
                "Invalid top-k geometry");
    if (!b) return;
    int blocks = std::min(int(b), layout_.ctas);
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "dcp_topk_merge", [&] {
      Candidates<index_t> c{scores.data_ptr<float>(), positions.data_ptr<index_t>(),
                            total_seqlen ? total_seqlen->data_ptr<int32_t>() : nullptr,
                            int(b), int(width), int(output.size(1)), interleave,
                            scores.stride(0), scores.stride(1),
                            positions.stride(0), positions.stride(1)};
      auto select = [&](auto items) {
        launch(topk_rows<decltype(items)::value, index_t>, blocks, stream(), topk_, c,
               output.data_ptr<index_t>(), counts.data_ptr<int>(), holders.data_ptr<bool>());
      };
      if (width <= 32) select(std::integral_constant<int, 1>{});
      else if (width <= 256) select(std::integral_constant<int, 8>{});
      else if (width <= 1024) select(std::integral_constant<int, 32>{});
      else select(std::integral_constant<int, 64>{});
    });
  }

 private:
  void init_layout(int rank, int size) {
    TORCH_CHECK(rank >= 0 && rank < size, "Invalid IPC rank");
    combine_.rank = topk_.rank = rank;
    combine_.size = topk_.size = size;
    combine_.max_ctas = topk_.max_ctas = layout_.ctas;
    size_t header_bytes = layout_.ctas * sizeof(CtaHeader);
    combine_.payload_offset = 2 * header_bytes;
    topk_.payload_offset = header_bytes + layout_.combine_bytes;
    combine_.source_bytes = layout_.combine_stride;
    topk_.source_bytes = layout_.key_stride;
  }

  void init_device_state() {
    check_residency(combine_rows);
    check_topk_residency<int32_t>();
    check_topk_residency<int64_t>();
    initialize<<<dim3(layout_.ctas, 2), 2 * Ranks, 0, stream()>>>(
        combine_.peer[combine_.rank], topk_.peer[topk_.rank]);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  cudaStream_t stream() const { return c10::cuda::getCurrentCUDAStream(device_.index()); }
  std::vector<Tensor> buffers_;
  void* local_ptr_ = nullptr;
  at::Device device_;
  Layout layout_;
  Group combine_{}, topk_{};
  bool connected_ = false;
  bool disconnected_ = false;
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("storage_geometry", [](int size, int b, int h, int d, int w, int k) {
    Layout layout(size, b, h, d, w, k);
    return std::make_pair(layout.ctas, layout.bytes);
  });
  pybind11::class_<Workspace>(m, "Workspace")
      .def(pybind11::init<std::vector<Tensor>, int, int, int, int, int, int>())
      .def(pybind11::init<int, int, int, int, int, int, int>())
      .def("handle", &Workspace::handle)
      .def("connect", &Workspace::connect)
      .def("disconnect", &Workspace::disconnect);
  m.def("dcp_push_combine", &Workspace::combine);
  m.def("dcp_topk_merge", &Workspace::topk,
        pybind11::arg("workspace"), pybind11::arg("scores"), pybind11::arg("positions"),
        pybind11::arg("interleave"), pybind11::arg("output"), pybind11::arg("counts"),
        pybind11::arg("holders"), pybind11::arg("total_seqlen") = pybind11::none());
}
