// CPU harness for source-extracted native descriptor emission. CUDA/Torch
// objects are test doubles; this does not certify the production CUDA ABI.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace torch {
enum Dtype { kBFloat16, kFloat8_e4m3fn, kUInt8, kFloat32, kInt64 };
struct Tensor {
    std::shared_ptr<std::vector<uint8_t>> bytes;
    std::size_t batch = 0, width = 0;
    Dtype dtype = kBFloat16;
    Tensor(std::size_t n, std::size_t b = 0, std::size_t s = 0,
           Dtype d = kBFloat16)
        : bytes(std::make_shared<std::vector<uint8_t>>(n)), batch(b), width(s), dtype(d) {}
    void* data_ptr() const { return bytes->data(); }
    template <typename T> T* data_ptr() const {
        return reinterpret_cast<T*>(bytes->data());
    }
    Dtype scalar_type() const { return dtype; }
};
}
namespace c10::cuda {
struct OptionalCUDAGuard { explicit OptionalCUDAGuard(int) {} };
}
static std::vector<int> trace;
namespace worker_detail {
struct alignas(16) uint4 { std::uint32_t x, y, z, w; };
struct Dim { int x = 0; };
static Dim blockIdx, threadIdx, blockDim{256};

struct ScopedCudaEvent { explicit ScopedCudaEvent(int) {} };
struct CopyStreamDrainGuard {
    explicit CopyStreamDrainGuard(int) {}
    template <typename T> void track(const T&) {}
    void arm() {}
};

// SOURCE_COPY_KERNEL

void LaunchUvaPageCopyKernel(uint8_t** src, uint8_t** dst, std::size_t,
                            int count, int, const std::int64_t* sizes) {
    trace.push_back(3);
    for (int i = 0; i < count; ++i) {
        assert(src[i] && dst[i] && sizes[i] > 0);
        blockIdx.x = i;
        for (int thread = 0; thread < 256; ++thread) {
            threadIdx.x = thread;
            UvaPageCopyKernelImpl(src, dst, 0, count, sizes);
        }
    }
}
}
using SequenceLengthVector = std::vector<std::size_t>;
using SequenceLengths = SequenceLengthVector;
struct KVAsyncTask {};
enum class CopyDirection { kDeviceToHost };

struct Geometry {
    std::size_t k_bytes;
    bool split;
    bool IsPageSplit() const { return split; }
    std::size_t KDataTokenBytes() const { return k_bytes; }
    std::size_t ScaleTokenBytes() const { return split ? 4 : 0; }
    std::size_t PageSizeTokens() const { return 64; }
    template <bool> std::size_t VTokenBytes() const { return k_bytes; }
    void EnsurePageBounds(std::int32_t page, std::string_view) const {
        if (page < 0 || page >= 8) throw std::out_of_range("page");
    }
    void ValidatePageCapacity(const std::vector<std::int32_t>& pages,
                              std::size_t end, std::string_view) const {
        if (end > pages.size() * 64) throw std::out_of_range("capacity");
    }
};
struct Layout {
    Geometry geometry;
    std::byte* KDataTokenAddress(std::byte* base, std::size_t layer,
                                std::int32_t page, std::size_t offset) const {
        return base + (layer * 8 + page) * 64 *
            (geometry.k_bytes + geometry.ScaleTokenBytes()) + offset * geometry.k_bytes;
    }
    std::byte* ScaleTokenAddress(std::byte* base, std::size_t layer,
                                std::int32_t page, std::size_t offset) const {
        return KDataTokenAddress(base, layer, page, 0) + 64 * geometry.k_bytes + offset * 4;
    }
    template <bool = true> std::byte* VPageAddress(
        std::byte* base, std::size_t layer, std::int32_t page) const {
        return base + (2 << 20) + (layer * 8 + page) * 64 * geometry.k_bytes;
    }
};
struct Backend {
    std::vector<std::byte> data = std::vector<std::byte>(4 << 20, std::byte{0xAB});
    std::byte* DataBase() { return data.data(); }
};
struct PageTable {
    std::map<std::int64_t, std::vector<std::int32_t>> rows{{11, {2, 4, 6}}, {22, {1, 3, 5}}};
    auto Pages(std::int64_t sid) const { return rows.at(sid); }
};

template <bool kHasVCache> struct View {
    struct BatchedKVEntry {
        std::size_t layer_idx;
        torch::Tensor k_tensor;
        std::optional<torch::Tensor> v_tensor, scale_tensor;
    };
    Geometry geometry_;
    Layout layout_;
    Backend backend_;
    PageTable page_table_;
    int device_index_ = 0;
    int logger_ = 0;
    std::shared_ptr<int> backend_owner_ = std::make_shared<int>(0);
    std::shared_ptr<int> pinned_mapping_ = std::make_shared<int>(0);
    struct StreamHandle { int stream() const { return 0; } };
    View(std::size_t kbytes, bool split) : geometry_{kbytes, split}, layout_{geometry_} {}
    void EnsureDeviceReady() const {}
    void EnsureNotShutDown(std::string_view) const {}
    std::size_t ResolvePhysicalLayer(std::size_t layer, std::string_view) const {
        if (layer >= 2) throw std::out_of_range("layer");
        return 1 - layer; // Non-identity mapping must also reach destinations.
    }
    std::size_t ValidateKTensorShape(const torch::Tensor& t, std::size_t batch) const {
        if (t.batch != batch) throw std::invalid_argument("batch");
        return t.width;
    }
    void ValidateVTensorShape(const torch::Tensor& t, std::size_t batch, std::size_t width) const {
        if (t.batch != batch || t.width != width) throw std::invalid_argument("V shape");
    }
    auto PrepareScaleTensor(std::optional<torch::Tensor> scales, std::size_t tokens, std::string_view) const {
        if (scales.has_value() != geometry_.split) throw std::invalid_argument("scales");
        if (scales && (scales->batch * scales->width != tokens || scales->dtype != torch::kFloat32))
            throw std::invalid_argument("scale shape/dtype");
        return scales;
    }
    void ValidateSequenceLengthsInput(const SequenceLengths& values, std::size_t batch, std::string_view) const {
        if (values.size() != batch) throw std::invalid_argument("lengths");
    }
    std::size_t ResolveSequenceLength(const SequenceLengths& values, std::size_t b,
        std::int64_t, std::optional<std::size_t> max, std::string_view) const {
        auto n = values.at(b);
        if (max && n > *max) throw std::out_of_range("width");
        return n;
    }
    static torch::Tensor PinnedPointerSlots(std::size_t regions, std::size_t capacity) {
        return torch::Tensor(2 * regions * capacity * sizeof(std::int64_t));
    }
    auto RecordProducerEvent() const { trace.push_back(1); return std::make_shared<int>(0); }
    StreamHandle CopyStreamHandle(CopyDirection) const { return {}; }
    static void WaitForProducerEvent(int, int) { trace.push_back(2); }
    static void SynchronizeWithEvent(int, const worker_detail::ScopedCudaEvent&,
                                     const worker_detail::CopyStreamDrainGuard&) {
        trace.push_back(4);
    }
    template <typename F> KVAsyncTask LaunchAsyncTask(F&& fn) const { fn(); return {}; }

    // SOURCE_METHODS
};

template <bool has_v> void check_layout(std::size_t kbytes, bool split) {
    View<has_v> view(kbytes, split);
    using Entry = typename View<has_v>::BatchedKVEntry;
    std::vector<Entry> entries;
    for (std::size_t layer = 0; layer < 2; ++layer) {
        Entry entry{layer, torch::Tensor(3 * 16 * kbytes, 3, 16,
                    split ? torch::kFloat8_e4m3fn : torch::kBFloat16), {}, {}};
        if constexpr (has_v) entry.v_tensor.emplace(3 * 16 * kbytes, 3, 16);
        if (split) entry.scale_tensor.emplace(3 * 16 * 4, 3, 16, torch::kFloat32);
        for (auto* t : {&entry.k_tensor, entry.v_tensor ? &*entry.v_tensor : nullptr,
                        entry.scale_tensor ? &*entry.scale_tensor : nullptr}) {
            if (!t) continue;
            for (std::size_t i = 0; i < t->bytes->size(); ++i) (*t->bytes)[i] = (i * 7 + layer * 13) % 251;
        }
        entries.push_back(entry);
    }
    auto expected = view.backend_.data;
    const std::size_t starts[] = {62, 60};
    const std::size_t counts[] = {4, 16};
    for (const auto& entry : entries) {
        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t t = 0; t < counts[row]; ++t) {
                const auto pos = starts[row] + t;
                const auto page = view.page_table_.rows.at(row == 0 ? 11 : 22)[pos / 64];
                const auto layer = 1 - entry.layer_idx;
                const auto copy = [&](const torch::Tensor& source, std::byte* dest, std::size_t bytes) {
                    std::memcpy(dest, source.bytes->data() + (row * 16 + t) * bytes, bytes);
                };
                copy(entry.k_tensor, view.layout_.KDataTokenAddress(expected.data(), layer, page, pos % 64), kbytes);
                if (entry.v_tensor) copy(*entry.v_tensor, view.layout_.VPageAddress(expected.data(), layer, page) + pos % 64 * kbytes, kbytes);
                if (entry.scale_tensor) copy(*entry.scale_tensor, view.layout_.ScaleTokenAddress(expected.data(), layer, page, pos % 64), 4);
            }
        }
    }
    trace.clear();
    view.AsyncAppendDecodeKVToHostVariableCountBatchedKernel(entries, {11, 22, 999}, {62, 60, 99999}, {4, 16, 0});
    assert(view.backend_.data == expected); // Rejected suffix and every guard byte untouched.
    assert((trace == std::vector<int>{1, 2, 3, 4}));
    trace.clear();
    view.AsyncAppendDecodeKVToHostVariableCountBatchedKernel(entries, {11, 22, 999}, {62, 60, 99999}, {0, 0, 0});
    assert(trace.empty());
    for (const auto& counts_bad : std::vector<std::vector<std::int64_t>>{{-1, 0, 0}, {17, 0, 0}, {0}}) {
        bool failed = false;
        try { view.AsyncAppendDecodeKVToHostVariableCountBatchedKernel(entries, {11, 22, 999}, {62, 60, 99999}, counts_bad); }
        catch (const std::exception&) { failed = true; }
        assert(failed && trace.empty());
    }
    bool failed = false;
    try { view.AsyncAppendDecodeKVToHostBatchedKernel(entries, {11, 22, 999}, {62, 60, 0}); }
    catch (const std::exception&) { failed = true; }
    assert(failed && trace.empty());
    // The old API still uses one-token source row strides and one launch.
    for (auto& entry : entries) {
        entry.k_tensor.batch = 2;
        entry.k_tensor.width = 1;
        if (entry.v_tensor) { entry.v_tensor->batch = 2; entry.v_tensor->width = 1; }
        if (entry.scale_tensor) { entry.scale_tensor->batch = 2; entry.scale_tensor->width = 1; }
    }
    view.AsyncAppendDecodeKVToHostBatchedKernel(entries, {11, 22}, {63, 64});
    assert((trace == std::vector<int>{1, 2, 3, 4}));
    for (const auto& entry : entries) {
        auto* dest = view.layout_.KDataTokenAddress(view.backend_.DataBase(),
                                                   1 - entry.layer_idx, 3, 0);
        assert(std::memcmp(dest, entry.k_tensor.bytes->data() + kbytes, kbytes) == 0);
    }
}
int main() {
    check_layout<true>(1024, false);
    check_layout<false>(1152, false);
    check_layout<false>(128, true);
    // Keep the original fixed-size copy mode (no sizes pointer) compatible.
    uint8_t src_data[37], dst_data[37]{};
    for (int i = 0; i < 37; ++i) src_data[i] = static_cast<uint8_t>(i);
    uint8_t* src[] = {src_data};
    uint8_t* dst[] = {dst_data};
    worker_detail::blockIdx.x = 0;
    for (int thread = 0; thread < 256; ++thread) {
        worker_detail::threadIdx.x = thread;
        worker_detail::UvaPageCopyKernelImpl(src, dst, 37, 1, nullptr);
    }
    assert(std::memcmp(src_data, dst_data, 37) == 0);
}
