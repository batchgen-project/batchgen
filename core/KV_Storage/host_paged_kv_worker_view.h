#ifndef HOST_PAGED_KV_WORKER_VIEW_H_
#define HOST_PAGED_KV_WORKER_VIEW_H_

#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <unistd.h>

#include "../Parameter_Server/posix_shm.h"
#include "../utils.h"
#include "host_kv_page_table.h"
#include "host_paged_kv_backend.h"
#include "host_paged_kv_config_utils.h"
#include "host_paged_kv_geometry.h"
#include "host_paged_kv_layout.h"
#include "spdlog/spdlog.h"
#include "util_measure_time.h"

namespace batchgen::kv {

namespace worker_detail {
void RegisterPinnedRange(void* base, std::size_t bytes, int device_index,
                         const std::shared_ptr<spdlog::logger>& logger);
void UnregisterPinnedRange(void* base, int device_index,
                           const std::shared_ptr<spdlog::logger>& logger);

inline void RetainUndrainedCopyResources(
    std::vector<std::shared_ptr<void>> resources) {
    if (resources.empty()) return;
    static std::mutex mu;
    // Intentional process-lifetime leak: a failed drain cannot prove DMA ended.
    static auto* pinned = new std::vector<std::shared_ptr<void>>();
    std::lock_guard<std::mutex> lock(mu);
    for (auto& res : resources) {
        if (res) pinned->push_back(std::move(res));
    }
}

struct CopyStreamDrainGuard {
    cudaStream_t stream;
    bool armed = false;
    std::vector<std::shared_ptr<void>> pin_on_undrained;

    explicit CopyStreamDrainGuard(cudaStream_t s) : stream(s) {}
    CopyStreamDrainGuard(const CopyStreamDrainGuard&) = delete;
    CopyStreamDrainGuard& operator=(const CopyStreamDrainGuard&) = delete;

    void arm() { armed = true; }
    void disarm() {
        armed = false;
        pin_on_undrained.clear();
    }
    template <typename T>
    void track(const std::shared_ptr<T>& ptr) {
        if (ptr) pin_on_undrained.push_back(std::static_pointer_cast<void>(ptr));
    }
    ~CopyStreamDrainGuard() noexcept {
        if (!armed) return;
        const cudaError_t err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            RetainUndrainedCopyResources(std::move(pin_on_undrained));
        }
    }
};

// A copy must keep both the host mapping and its CUDA registrations alive.
// Sharing this lease lets an undrained task outlive the worker view itself.
struct PinnedHostMapping {
    std::shared_ptr<HostPagedKVBackend> backend;
    std::vector<void*> segments;
    int device_index;
    std::shared_ptr<spdlog::logger> logger;

    PinnedHostMapping(std::shared_ptr<HostPagedKVBackend> owner, int device,
                      std::shared_ptr<spdlog::logger> log)
        : backend(std::move(owner)),
          device_index(device),
          logger(std::move(log)) {}

    void Unregister() {
        while (!segments.empty()) {
            UnregisterPinnedRange(segments.back(), device_index, logger);
            segments.pop_back();
        }
    }

    ~PinnedHostMapping() noexcept {
        try {
            Unregister();
        } catch (const std::exception& ex) {
            // Do not unmap a range whose CUDA registration is still live.
            RetainUndrainedCopyResources({backend});
            logger->error("Failed to unregister host KV mapping: {}",
                          ex.what());
        }
    }
};

class ScopedCudaEvent final {
   public:
    explicit ScopedCudaEvent(std::shared_ptr<spdlog::logger> logger,
                             unsigned int flags = cudaEventDisableTiming)
        : logger_(std::move(logger)) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent(ScopedCudaEvent&&) = delete;
    ScopedCudaEvent& operator=(ScopedCudaEvent&&) = delete;

    ~ScopedCudaEvent() {
        if (event_ == nullptr) {
            return;
        }
        const auto status = cudaEventDestroy(event_);
        if (status != cudaSuccess && logger_ != nullptr) {
            logger_->error("Failed to destroy CUDA event: {}",
                           cudaGetErrorString(status));
        }
    }

    [[nodiscard]] cudaEvent_t get() const { return event_; }

   private:
    cudaEvent_t event_ = nullptr;
    std::shared_ptr<spdlog::logger> logger_;
};

// Thread-safe pool of reusable non-timing CUDA events. Eliminates per-call
// cudaEventCreateWithFlags / cudaEventDestroy overhead in RecordProducerEvent
// and SynchronizeWithEvent on the page_boundary hot path.
class CudaEventPool final
    : public std::enable_shared_from_this<CudaEventPool> {
   public:
    CudaEventPool(int device_index, std::shared_ptr<spdlog::logger> logger)
        : device_index_(device_index), logger_(std::move(logger)) {}

    CudaEventPool(const CudaEventPool&) = delete;
    CudaEventPool& operator=(const CudaEventPool&) = delete;

    ~CudaEventPool() { Clear(); }

    std::shared_ptr<ScopedCudaEvent> Acquire() {
        ScopedCudaEvent* raw = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!free_events_.empty()) {
                raw = free_events_.back().release();
                free_events_.pop_back();
            }
        }
        if (raw == nullptr) {
            c10::cuda::OptionalCUDAGuard guard(device_index_);
            raw = new ScopedCudaEvent(logger_);
        }
        std::weak_ptr<CudaEventPool> weak_pool = shared_from_this();
        return std::shared_ptr<ScopedCudaEvent>(
            raw, [weak_pool](ScopedCudaEvent* ev) noexcept {
                if (ev == nullptr) {
                    return;
                }
                if (auto pool = weak_pool.lock()) {
                    pool->Release(std::unique_ptr<ScopedCudaEvent>(ev));
                } else {
                    delete ev;
                }
            });
    }

    void Release(std::unique_ptr<ScopedCudaEvent> ev) noexcept {
        if (ev == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) {
            return;
        }
        free_events_.push_back(std::move(ev));
    }

    void Clear() noexcept {
        std::vector<std::unique_ptr<ScopedCudaEvent>> to_free;
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
            to_free.swap(free_events_);
        }
        if (!to_free.empty() && device_index_ >= 0) {
            try {
                c10::cuda::OptionalCUDAGuard guard(device_index_);
                to_free.clear();
            } catch (...) {
            }
        }
    }

   private:
    int device_index_ = -1;
    std::shared_ptr<spdlog::logger> logger_;
    std::mutex mu_;
    bool closed_ = false;
    std::vector<std::unique_ptr<ScopedCudaEvent>> free_events_;
};

void LaunchUvaPageCopyKernel(uint8_t** src_ptrs, uint8_t** dst_ptrs,
                             std::size_t page_size_bytes, int num_pages,
                             cudaStream_t stream,
                             const std::int64_t* copy_sizes = nullptr);

class AsyncTaskCompletion {
   public:
    virtual ~AsyncTaskCompletion() = default;
    virtual bool Done() = 0;
    virtual void Wait() = 0;
};

// Pooled pinned host staging buffers + reusable CUDA events for decode D2H
// copy-engine DMA. Avoids per-step cudaHostAlloc / cudaEventCreate
// and eliminates background std::async CUDA calls that contend with main-thread
// cudaGraphLaunch on the CUDA driver context lock.
class DecodeDmaStagingPool final {
   public:
    struct Slot {
        int device_index = -1;
        void* pinned_buf = nullptr;
        std::size_t capacity_bytes = 0;
        cudaEvent_t producer_event = nullptr;
        cudaEvent_t done_event = nullptr;

        explicit Slot(int dev) : device_index(dev) {
            c10::cuda::OptionalCUDAGuard guard(device_index);
            CUDA_CHECK(cudaEventCreateWithFlags(&producer_event,
                                                cudaEventDisableTiming));
            CUDA_CHECK(
                cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming));
        }

        Slot(const Slot&) = delete;
        Slot& operator=(const Slot&) = delete;

        ~Slot() {
            if (device_index >= 0) {
                try {
                    c10::cuda::OptionalCUDAGuard guard(device_index);
                    if (done_event != nullptr) {
                        cudaEventDestroy(done_event);
                    }
                    if (producer_event != nullptr) {
                        cudaEventDestroy(producer_event);
                    }
                    if (pinned_buf != nullptr) {
                        cudaFreeHost(pinned_buf);
                    }
                } catch (...) {
                }
            }
        }

        void EnsureCapacity(std::size_t required_bytes) {
            if (required_bytes <= capacity_bytes) {
                return;
            }
            c10::cuda::OptionalCUDAGuard guard(device_index);
            if (pinned_buf != nullptr) {
                CUDA_CHECK(cudaFreeHost(pinned_buf));
                pinned_buf = nullptr;
                capacity_bytes = 0;
            }
            const std::size_t alloc_bytes =
                std::max<std::size_t>(required_bytes, 64 * 1024);
            CUDA_CHECK(
                cudaHostAlloc(&pinned_buf, alloc_bytes, cudaHostAllocDefault));
            capacity_bytes = alloc_bytes;
        }
    };

    explicit DecodeDmaStagingPool(int device_index)
        : device_index_(device_index) {}

    std::unique_ptr<Slot> Acquire() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!free_slots_.empty()) {
                auto slot = std::move(free_slots_.back());
                free_slots_.pop_back();
                return slot;
            }
        }
        return std::make_unique<Slot>(device_index_);
    }

    void Release(std::unique_ptr<Slot> slot) noexcept {
        if (slot == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) {
            return;
        }
        free_slots_.push_back(std::move(slot));
    }

    void Clear() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        free_slots_.clear();
    }

   private:
    int device_index_ = -1;
    std::mutex mu_;
    bool closed_ = false;
    std::vector<std::unique_ptr<Slot>> free_slots_;
};

// Pooled pinned host pointer arrays for UVA page-copy kernel launches.
// Eliminates per-load cudaHostAlloc / cudaFreeHost on the boundary hot path.
// Each slot is acquired and grown on the calling thread, and returned to the
// pool ONLY after SynchronizeWithEvent(cuda_stream) finishes on the worker
// thread, guaranteeing no in-flight kernel ever reads a reused slot.
class PinnedPointerSlotPool final {
   public:
    struct Slot {
        int device_index = -1;
        torch::Tensor tensor;
        std::size_t capacity_elements = 0;

        explicit Slot(int dev) : device_index(dev) {}

        void EnsureCapacity(std::size_t required_elements) {
            if (required_elements <= capacity_elements && tensor.defined()) {
                return;
            }
            c10::cuda::OptionalCUDAGuard guard(device_index);
            std::size_t alloc_elements =
                capacity_elements > 0 ? capacity_elements : 4096;
            while (alloc_elements < required_elements) {
                if (alloc_elements >
                    std::numeric_limits<std::size_t>::max() / 2) {
                    alloc_elements = required_elements;
                    break;
                }
                alloc_elements *= 2;
            }
            tensor = torch::empty(
                {static_cast<std::int64_t>(alloc_elements)},
                torch::TensorOptions()
                    .dtype(torch::kInt64)
                    .pinned_memory(true));
            capacity_elements = alloc_elements;
        }
    };

    explicit PinnedPointerSlotPool(int device_index)
        : device_index_(device_index) {}

    std::unique_ptr<Slot> Acquire(std::size_t required_elements) {
        std::unique_ptr<Slot> slot;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!free_slots_.empty()) {
                slot = std::move(free_slots_.back());
                free_slots_.pop_back();
            }
        }
        if (slot == nullptr) {
            slot = std::make_unique<Slot>(device_index_);
        }
        slot->EnsureCapacity(required_elements);
        return slot;
    }

    void Release(std::unique_ptr<Slot> slot) noexcept {
        if (slot == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) {
            return;
        }
        free_slots_.push_back(std::move(slot));
    }

    void Clear() noexcept {
        std::vector<std::unique_ptr<Slot>> to_free;
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
            to_free.swap(free_slots_);
        }
        to_free.clear();
    }

   private:
    int device_index_ = -1;
    std::mutex mu_;
    bool closed_ = false;
    std::vector<std::unique_ptr<Slot>> free_slots_;
};

struct PinnedPointerSlotLease final {
    std::shared_ptr<PinnedPointerSlotPool> pool;
    std::unique_ptr<PinnedPointerSlotPool::Slot> slot;
    bool release_to_pool = true;

    PinnedPointerSlotLease(std::shared_ptr<PinnedPointerSlotPool> p,
                           std::unique_ptr<PinnedPointerSlotPool::Slot> s)
        : pool(std::move(p)), slot(std::move(s)) {}

    PinnedPointerSlotLease(const PinnedPointerSlotLease&) = delete;
    PinnedPointerSlotLease& operator=(const PinnedPointerSlotLease&) = delete;

    ~PinnedPointerSlotLease() {
        if (release_to_pool && pool != nullptr && slot != nullptr) {
            pool->Release(std::move(slot));
        }
    }
};

// Persistent single worker thread replacing per-call std::async thread spawns.
// Lazily started on first Submit() and cleanly drained and joined on Stop()
// (invoked before copy streams and pinned memory are torn down).
class PersistentAsyncWorker final {
   public:
    PersistentAsyncWorker() = default;
    PersistentAsyncWorker(const PersistentAsyncWorker&) = delete;
    PersistentAsyncWorker& operator=(const PersistentAsyncWorker&) = delete;

    ~PersistentAsyncWorker() { Stop(); }

    void EnsureRunning() {
        std::lock_guard<std::mutex> lock(mu_);
        stopped_ = false;
        if (!worker_.joinable()) {
            worker_ = std::thread([this]() { RunLoop(); });
        }
    }

    void Stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    template <typename Fn>
    std::shared_future<void> Submit(Fn&& fn) {
        std::packaged_task<void()> task(std::forward<Fn>(fn));
        std::shared_future<void> future = task.get_future().share();
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) {
                throw std::runtime_error(
                    "HostPagedKVWorkerView async worker has been stopped");
            }
            if (!worker_.joinable()) {
                worker_ = std::thread([this]() { RunLoop(); });
            }
            queue_.emplace_back(std::move(task));
        }
        cv_.notify_one();
        return future;
    }

   private:
    void RunLoop() {
        while (true) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this]() {
                    return stopped_ || !queue_.empty();
                });
                if (queue_.empty()) {
                    if (stopped_) {
                        return;
                    }
                    continue;
                }
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> queue_;
    bool stopped_ = false;
    std::thread worker_;
};

// Enqueue contiguous D2H runs via copy-engine cudaMemcpyAsync. When layers
// live in one contiguous GPU slab (e.g. whole-model graph staged clone), all
// layers coalesce into a single cudaMemcpyAsync call.
template <typename PtrAtFn>
inline void EnqueueCoalescedD2H(std::size_t num_entries,
                                std::size_t entry_bytes,
                                std::byte* dst_base,
                                cudaStream_t stream,
                                PtrAtFn&& ptr_at) {
    if (num_entries == 0 || entry_bytes == 0) {
        return;
    }
    std::size_t i = 0;
    while (i < num_entries) {
        const auto* run_src = ptr_at(i);
        const std::size_t run_start = i;
        std::size_t run_bytes = entry_bytes;
        ++i;
        while (i < num_entries) {
            const auto* next_src = ptr_at(i);
            if (next_src == run_src + run_bytes) {
                run_bytes += entry_bytes;
                ++i;
            } else {
                break;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<void*>(dst_base + run_start * entry_bytes),
            static_cast<const void*>(run_src), run_bytes,
            cudaMemcpyDeviceToHost, stream));
    }
}
}  // namespace worker_detail

struct KVAsyncTask {
    KVAsyncTask() = default;
    KVAsyncTask(std::uint64_t id, std::shared_future<void> future)
        : id_(id), future_(std::move(future)) {}
    KVAsyncTask(std::uint64_t id,
                std::shared_ptr<worker_detail::AsyncTaskCompletion> completion)
        : id_(id), completion_(std::move(completion)) {}

    [[nodiscard]] std::uint64_t id() const { return id_; }

    [[nodiscard]] bool done() const {
        if (completion_ != nullptr) {
            return completion_->Done();
        }
        if (!future_.valid()) {
            return true;
        }
        return future_.wait_for(std::chrono::seconds(0)) ==
               std::future_status::ready;
    }

    void wait() const {
        if (completion_ != nullptr) {
            completion_->Wait();
            return;
        }
        if (future_.valid()) {
            future_.get();
        }
    }

    void result() const { wait(); }

   private:
    std::uint64_t id_ = 0;
    std::shared_future<void> future_;
    std::shared_ptr<worker_detail::AsyncTaskCompletion> completion_;
};

using SequenceLengthMap = std::unordered_map<std::int64_t, std::size_t>;
using SequenceLengthVector = std::vector<std::size_t>;
using SequenceLengths = std::variant<SequenceLengthMap, SequenceLengthVector>;

using SequenceLengthMap = batchgen::kv::SequenceLengthMap;
using SequenceLengthVector = batchgen::kv::SequenceLengthVector;
using SequenceLengths = batchgen::kv::SequenceLengths;

struct IdentityLayerMapper {
    static constexpr bool kMapped = false;

    explicit IdentityLayerMapper(const HostPagedKVConfig&) {}

    [[nodiscard]] std::size_t Resolve(std::size_t logical_layer_idx,
                                      const HostPagedKVGeometry& geometry,
                                      std::string_view context) const {
        geometry.EnsureLayerBounds(logical_layer_idx, context);
        return logical_layer_idx;
    }
};

struct VectorLayerMapper {
    static constexpr bool kMapped = true;

    explicit VectorLayerMapper(const HostPagedKVConfig& config)
        : logical_to_physical_layer_(config.logical_to_physical_layer) {
        if (logical_to_physical_layer_.empty()) {
            throw std::invalid_argument(
                "Mapped HostPagedKVWorkerView requires "
                "logical_to_physical_layer");
        }
        const bool has_physical_layer = std::any_of(
            logical_to_physical_layer_.begin(),
            logical_to_physical_layer_.end(),
            [](std::int32_t physical_layer) { return physical_layer >= 0; });
        if (!has_physical_layer) {
            throw std::invalid_argument(
                "Mapped HostPagedKVWorkerView requires at least one "
                "logical_to_physical_layer entry with a non-negative physical "
                "layer id");
        }
    }

    [[nodiscard]] std::size_t Resolve(std::size_t logical_layer_idx,
                                      const HostPagedKVGeometry& geometry,
                                      std::string_view context) const {
        if (logical_layer_idx >= logical_to_physical_layer_.size()) {
            std::ostringstream oss;
            oss << context << ": logical layer id " << logical_layer_idx
                << " exceeds mapping size "
                << logical_to_physical_layer_.size();
            throw std::out_of_range(oss.str());
        }
        const std::int32_t physical_layer =
            logical_to_physical_layer_[logical_layer_idx];
        if (physical_layer < 0) {
            std::ostringstream oss;
            oss << context << ": logical layer id " << logical_layer_idx
                << " has no physical layer id in this HostPagedKVWorkerView";
            throw std::out_of_range(oss.str());
        }
        const auto physical_layer_idx =
            static_cast<std::size_t>(physical_layer);
        geometry.EnsureLayerBounds(physical_layer_idx, context);
        return physical_layer_idx;
    }

    [[nodiscard]] std::size_t logical_layer_count() const noexcept {
        return logical_to_physical_layer_.size();
    }

   private:
    LayerMapping logical_to_physical_layer_;
};

template <HostKVMode Mode, typename Layout = HostPagedKVLayout<Mode>,
          typename LayerMapper = IdentityLayerMapper>
class HostPagedKVWorkerView : private LayerMapper {
   private:
    struct SanitizedConfigTag {};

   public:
    using ModeTraits = HostKVModeTraits<Mode>;
    static_assert(std::is_copy_constructible_v<Layout>);
    static_assert(std::is_copy_constructible_v<HostPagedKVGeometry>);
    static constexpr HostKVMode kMode = Mode;
    static constexpr bool kHasVCache = Layout::kHasVCache;
    static constexpr bool kUsesLogicalLayerMapping = LayerMapper::kMapped;

    explicit HostPagedKVWorkerView(const EngineConfig& engine_config,
                                   const ModelConfig& model_config)
        : HostPagedKVWorkerView(config::BuildHostPagedKVConfig(
              engine_config, model_config)) {}

    explicit HostPagedKVWorkerView(const HostPagedKVConfig& config)
        : HostPagedKVWorkerView(
              detail::SanitizeConfig(ModeTraits::Adjust(config)),
              SanitizedConfigTag{}) {}

   private:
    HostPagedKVWorkerView(HostPagedKVConfig config, SanitizedConfigTag)
        : LayerMapper(config),
          config_(std::move(config)),
          geometry_(config_),
          layout_(config_),
          backend_owner_(std::make_shared<HostPagedKVBackend>(
              config_, layout_.DataSectionBytes(), layout_.Fingerprint(),
              Layout::kHasVCache)),
          backend_(*backend_owner_),
          logger_(init_logger(config_.log_level,
                              config_.logger_name.empty()
                                  ? "HostPagedKVWorkerView"
                                  : config_.logger_name)) {
        // Geometry borrows its config. Copies captured by tasks must refer to
        // the backend they own, not to the worker view's shorter-lived config.
        geometry_.Reset(backend_.config());
    }

   public:
    HostPagedKVWorkerView(const HostPagedKVWorkerView&) = delete;
    HostPagedKVWorkerView& operator=(const HostPagedKVWorkerView&) = delete;
    HostPagedKVWorkerView(HostPagedKVWorkerView&&) = delete;
    HostPagedKVWorkerView& operator=(HostPagedKVWorkerView&&) = delete;

    ~HostPagedKVWorkerView() {
        shutdown_ = true;
        try {
            async_worker_.Stop();
            ResetCopyStreams();
            UnregisterPinnedMemory();
        } catch (const std::exception& ex) {
            logger_->error(
                "Failed to unregister HostPagedKVWorkerView pinned range: "
                "{}",
                ex.what());
        }
    }

    void Initialize(int device_index, bool create_region = false) {
        shutdown_ = false;
        if (device_index < 0) {
            throw std::invalid_argument(
                "device_index must be greater than or equal to zero");
        }
        device_index_ = device_index;
        logger_->info(
            "Attaching HostPagedKVWorkerView (device_index={}, "
            "create_region={})",
            device_index_, create_region);
        backend_.Initialize(create_region);
        const HostPagedKVStats stats = backend_.CollectStats();
        const auto duration_us =
            util::MeasureTime([this] { RegisterPinnedMemory(); });
        async_worker_.EnsureRunning();
        InitializeCopyStreams();
        const double duration_sec =
            std::chrono::duration_cast<std::chrono::duration<double>>(
                duration_us)
                .count();

        logger_->info(
            "HostPagedKVWorkerView ready "
            "(device_index={}, create_region={}, total_pages={}, "
            "free_pages={}, "
            "data_bytes={:.3f}GB, total_bytes={:.3f}GB), "
            "pinned_mem_setup={:.3f}s)",
            device_index_, create_region, stats.num_total_pages,
            stats.num_free_pages, BytesToGigabytes(layout_.DataSectionBytes()),
            BytesToGigabytes(stats.total_bytes), duration_sec);
    }

    std::vector<std::vector<std::int32_t>> AllocatePagesForSequences(
        const std::vector<std::int64_t>& sequence_ids,
        const std::vector<std::size_t>& num_tokens) {
        if (sequence_ids.size() != num_tokens.size()) {
            throw std::invalid_argument(
                "sequence_ids and num_tokens must have the same length");
        }
        EnsureSequencesRegistered(sequence_ids);
        for (std::size_t i = 0; i < num_tokens.size(); ++i) {
            if (num_tokens[i] == 0) {
                throw std::invalid_argument(
                    "num_tokens must be greater than zero");
            }
        }
        auto allocated_pages =
            backend_.AcquirePagesForSequences(sequence_ids, num_tokens);
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            AppendAllocatedPages(sequence_ids[i], allocated_pages[i]);
        }
        return allocated_pages;
    }

    std::vector<std::int32_t> GrowSequencePages(
        std::int64_t sequence_id, std::size_t num_pages) {
        if (num_pages == 0) {
            throw std::invalid_argument(
                "GrowSequencePages: num_pages must be greater than zero");
        }
        EnsureSequenceRegistered(sequence_id);
        auto new_pages = backend_.AcquirePages(sequence_id, num_pages);
        AppendAllocatedPages(sequence_id, new_pages);
        return new_pages;
    }

    void AttachSharedPrefixPages(
        std::int64_t sequence_id,
        const std::vector<std::int32_t>& page_ids) {
        if (page_ids.empty()) {
            return;
        }
        EnsureSequenceRegistered(sequence_id);
        const auto current_pages = page_table_.Pages(sequence_id);
        if (current_pages.size() >= page_ids.size() &&
            std::equal(page_ids.begin(), page_ids.end(),
                       current_pages.begin())) {
            return;
        }
        if (!current_pages.empty()) {
            throw std::logic_error(
                "AttachSharedPrefixPages requires an empty page table or an "
                "identical existing prefix");
        }
        page_table_.PrependPages(sequence_id, page_ids);
    }

    void AttachSharedPrefixPagesForSequences(
        const std::vector<std::int64_t>& sequence_ids,
        const std::vector<std::vector<std::int32_t>>& page_ids_by_sequence) {
        if (sequence_ids.size() != page_ids_by_sequence.size()) {
            throw std::invalid_argument(
                "sequence_ids and page_ids_by_sequence must have the same "
                "length");
        }
        EnsureSequencesRegistered(sequence_ids);
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            if (!page_ids_by_sequence[i].empty()) {
                AttachSharedPrefixPages(sequence_ids[i],
                                        page_ids_by_sequence[i]);
            }
        }
    }

    std::vector<std::vector<std::int32_t>> GrowPagesForSequences(
        const std::vector<std::int64_t>& sequence_ids,
        const std::vector<std::size_t>& num_pages) {
        if (sequence_ids.size() != num_pages.size()) {
            throw std::invalid_argument(
                "sequence_ids and num_pages must have the same length");
        }
        if (sequence_ids.empty()) {
            return {};
        }
        EnsureSequencesRegistered(sequence_ids);
        std::vector<std::vector<std::int32_t>> allocations;
        allocations.reserve(sequence_ids.size());
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            const std::size_t pages = num_pages[i];
            if (pages == 0) {
                throw std::invalid_argument(
                    "GrowPagesForSequences: num_pages entries must be greater "
                    "than zero");
            }
            allocations.emplace_back(
                GrowSequencePages(sequence_ids[i], pages));
        }
        return allocations;
    }

    void Shutdown() {
        shutdown_ = true;
        logger_->info("Shutting down HostPagedKVWorkerView (device_index={})",
                      device_index_);
        async_worker_.Stop();
        ResetCopyStreams();
        UnregisterPinnedMemory();
        page_table_.Clear();
    }

    KVAsyncTask AsyncLoadLayerKVToDevice(
        torch::Tensor sequence_ids, torch::Tensor k_device_ptrs,
        std::optional<torch::Tensor> v_device_ptrs = std::nullopt) {
        EnsureNotShutDown("AsyncLoadLayerKVToDevice");
        EnsureDeviceReady();
        constexpr std::string_view kOpName = "AsyncLoadLayerKVToDevice";
        auto batch = PrepareDevicePointerBatch(
            std::move(sequence_ids), std::move(k_device_ptrs),
            std::move(v_device_ptrs), kOpName);
        const auto sequence_vector = TensorToInt64Vector(batch.sequence_ids);
        EnsureSequencesRegistered(sequence_vector);
        const auto page_table = BuildPageTable(sequence_vector);
        const auto start = std::chrono::high_resolution_clock::now();
        const std::size_t total_pages = std::accumulate(
            page_table.begin(), page_table.end(), static_cast<std::size_t>(0),
            [](std::size_t sum, const std::vector<std::int32_t>& pages) {
                return sum + pages.size();
            });
        const auto pointer_columns =
            static_cast<std::size_t>(batch.k_device_ptrs.size(1));
        if (pointer_columns != total_pages) {
            std::ostringstream oss;
            oss << kOpName << ": pointer tensor columns (" << pointer_columns
                << ") must equal total host pages (" << total_pages << ")";
            throw std::invalid_argument(oss.str());
        }
        std::vector<std::size_t> sequence_offsets(page_table.size(), 0);
        std::size_t running_offset = 0;
        for (std::size_t seq_idx = 0; seq_idx < page_table.size(); ++seq_idx) {
            sequence_offsets[seq_idx] = running_offset;
            running_offset += page_table[seq_idx].size();
        }
        if (running_offset != total_pages) {
            throw std::logic_error(
                "AsyncLoadLayerKVToDevice: mismatch computing page offsets");
        }
        const std::size_t num_layers = config_.num_layers;
        const std::size_t copy_entries = num_layers * total_pages;
        if (copy_entries == 0) {
            return LaunchAsyncTask([] {});
        }
        const auto kernel_limit =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (copy_entries > kernel_limit) {
            std::ostringstream oss;
            oss << kOpName << ": num_pages=" << copy_entries
                << " exceeds kernel limit=" << kernel_limit;
            throw std::invalid_argument(oss.str());
        }
        const auto end = std::chrono::high_resolution_clock::now();
        double prep_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(end - start)
                .count();
        logger_->debug(
            "Prepared AsyncLoadLayerKVToDevice (num_layers={}, total_pages={}, "
            "prep_time_ms={:.3f})",
            num_layers, total_pages, prep_ms);
        std::shared_ptr<worker_detail::PinnedPointerSlotLease> pointer_lease;
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080
        pointer_lease = AcquirePinnedPointerSlots(
            kHasVCache && batch.v_device_ptrs.has_value() ? 2 : 1,
            copy_entries);
#endif
        auto producer_event = RecordProducerEvent();
        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kHostToDevice),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_, layout = layout_, geometry = geometry_,
            host_base = backend_.DataBase(),
            event_pool = event_pool_,
            batch = std::move(batch),
            pointer_lease = std::move(pointer_lease),
            page_table = std::move(page_table),
            sequence_offsets = std::move(sequence_offsets),
            total_pages, num_layers, pointer_columns,
            copy_entries, producer_event, kOpName]() mutable {
            const auto start = std::chrono::high_resolution_clock::now();
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            auto done_event = event_pool != nullptr
                                  ? event_pool->Acquire()
                                  : std::make_shared<worker_detail::ScopedCudaEvent>(
                                        logger);
            const auto cuda_stream = copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            if (pointer_lease != nullptr) {
                drain_guard.track(pointer_lease);
            }
            drain_guard.track(
                std::make_shared<decltype(batch)>(batch));
            WaitForProducerEvent(cuda_stream, *producer_event);
            const std::size_t k_page_bytes = layout.KPageBytes();
            if (k_page_bytes == 0) {
                return;
            }

            auto* k_dest_ptr =
                batch.k_device_ptrs.template data_ptr<std::int64_t>();
            const std::int64_t* v_dest_ptr =
                batch.v_device_ptrs.has_value()
                    ? batch.v_device_ptrs->template data_ptr<std::int64_t>()
                    : nullptr;
            const auto row_stride = pointer_columns;
            auto build_plan = [&](const std::int64_t* dest_ptrs,
                                  auto&& host_ptr_provider) {
                return BuildPageCopyPlan(
                    layout, host_base, geometry,
                    page_table, sequence_offsets, num_layers, row_stride,
                    copy_entries, dest_ptrs,
                    std::forward<decltype(host_ptr_provider)>(
                        host_ptr_provider),
                    kOpName);
            };

            const auto k_plan = build_plan(
                k_dest_ptr,
                [](const Layout& plan_layout, std::byte* base,
                   std::size_t layer_idx, std::int32_t page_idx) -> void* {
                    return plan_layout.KPageAddress(base, layer_idx, page_idx);
                });
            const auto end = std::chrono::high_resolution_clock::now();
            double plan_ms =
                std::chrono::duration_cast<
                    std::chrono::duration<double, std::milli>>(end - start)
                    .count();
            logger->debug(
                "Built K page copy plan (num_layers={}, total_pages={}, "
                "plan_time_ms={:.3f})",
                num_layers, total_pages, plan_ms);

            std::optional<PageCopyPlan> v_plan;
            if constexpr (kHasVCache) {
                if (v_dest_ptr != nullptr) {
                    v_plan = build_plan(
                        v_dest_ptr,
                        [](const Layout& plan_layout, std::byte* base,
                           std::size_t layer_idx, std::int32_t page_idx) -> void* {
                            return plan_layout.template VPageAddress<>(
                                base, layer_idx, page_idx);
                        });
                }
            }

            drain_guard.arm();
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = false;
            }
            LaunchPlanToDevice(k_plan, pointer_lease, 0, copy_entries,
                               k_page_bytes, cuda_stream);

            if constexpr (kHasVCache) {
                if (v_plan.has_value()) {
                    const std::size_t v_page_bytes = layout.VPageBytes();
                    LaunchPlanToDevice(*v_plan, pointer_lease, 1, copy_entries,
                                       v_page_bytes, cuda_stream);
                }
            }
            logger->debug(
                "AsyncLoadLayerKVToDevice completed (num_layers={}, "
                "total_pages={}, "
                "k_page_bytes={})",
                num_layers, total_pages, k_page_bytes);
            SynchronizeWithEvent(cuda_stream, *done_event, drain_guard);
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = true;
            }
        });
    }

    KVAsyncTask AsyncLoadLayerPagedKVToDevice(
        torch::Tensor sequence_ids, torch::Tensor active_page_counts,
        torch::Tensor k_device_ptrs,
        std::optional<torch::Tensor> v_device_ptrs = std::nullopt) {
        EnsureNotShutDown("AsyncLoadLayerPagedKVToDevice");
        EnsureDeviceReady();
        constexpr std::string_view kOpName =
            "AsyncLoadLayerPagedKVToDevice";

        auto validated_ids = ValidateCpuTensor1D(
            std::move(sequence_ids), torch::kInt64, "sequence_ids",
            kOpName);
        const auto batch_size =
            static_cast<std::size_t>(validated_ids.size(0));

        auto validated_counts = ValidatePageCountTensor(
            std::move(active_page_counts), batch_size, kOpName);

        auto validated_k_ptrs = ValidatePointerTensor3D(
            std::move(k_device_ptrs), "k_device_ptrs", batch_size,
            kOpName);

        std::optional<torch::Tensor> validated_v_ptrs;
        if (v_device_ptrs.has_value()) {
            if constexpr (!kHasVCache) {
                throw std::invalid_argument(std::string(kOpName) +
                                            ": V cache is disabled");
            }
            auto tensor = ValidatePointerTensor3D(
                std::move(*v_device_ptrs), "v_device_ptrs", batch_size,
                kOpName);
            if (tensor.sizes() != validated_k_ptrs.sizes()) {
                std::ostringstream oss;
                oss << kOpName
                    << ": v_device_ptrs must match k_device_ptrs shape";
                throw std::invalid_argument(oss.str());
            }
            validated_v_ptrs = std::move(tensor);
        }

        if (batch_size == 0) {
            return LaunchAsyncTask([] {});
        }

        const auto prep_start = std::chrono::high_resolution_clock::now();
        auto sequence_vector = TensorToInt64Vector(validated_ids);
        EnsureSequencesRegistered(sequence_vector);
        auto page_counts = TensorToSizeVector(
            validated_counts, "active_page_counts", kOpName);
        auto page_table = BuildPageTable(sequence_vector);

        for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
            const std::size_t requested = page_counts[seq_idx];
            const auto available = page_table[seq_idx].size();
            if (requested > available) {
                std::ostringstream oss;
                oss << kOpName << ": requested pages " << requested
                    << " exceed host allocation " << available
                    << " for sequence " << sequence_vector[seq_idx];
                throw std::out_of_range(oss.str());
            }
            page_table[seq_idx].resize(requested);
        }

        return LaunchHostPageTableLoadToDevice(
            std::move(page_table), page_counts, std::move(validated_k_ptrs),
            std::move(validated_v_ptrs), kOpName, prep_start);
    }

    KVAsyncTask AsyncLoadLayerPagedKVToDeviceFlat(
        std::vector<std::int64_t> sequence_ids,
        std::vector<std::int64_t> active_page_counts,
        std::vector<std::int64_t> total_pages_per_seq,
        torch::Tensor k_device_ptrs_2d,
        std::optional<torch::Tensor> v_device_ptrs_2d = std::nullopt,
        std::vector<torch::Tensor> tensors = {},
        std::optional<torch::Tensor> host_page_offsets = std::nullopt) {
        EnsureNotShutDown("AsyncLoadLayerPagedKVToDeviceFlat");
        EnsureDeviceReady();
        constexpr std::string_view kOpName =
            "AsyncLoadLayerPagedKVToDeviceFlat";

        const std::size_t batch_size = sequence_ids.size();
        if (active_page_counts.size() != batch_size) {
            std::ostringstream oss;
            oss << kOpName << ": active_page_counts length="
                << active_page_counts.size()
                << " does not match sequence_ids length=" << batch_size;
            throw std::out_of_range(oss.str());
        }
        if (total_pages_per_seq.size() != batch_size) {
            std::ostringstream oss;
            oss << kOpName << ": total_pages_per_seq length="
                << total_pages_per_seq.size()
                << " does not match sequence_ids length=" << batch_size;
            throw std::out_of_range(oss.str());
        }

        std::optional<torch::Tensor> validated_offsets;
        std::vector<std::size_t> offsets(batch_size, 0);
        if (host_page_offsets.has_value()) {
            torch::Tensor offset_tensor = ValidateCpuTensor1D(
                std::move(*host_page_offsets), torch::kInt64,
                "host_page_offsets", kOpName);
            if (static_cast<std::size_t>(offset_tensor.size(0)) != batch_size) {
                std::ostringstream oss;
                oss << kOpName << ": host_page_offsets length="
                    << offset_tensor.size(0)
                    << " does not match sequence_ids length=" << batch_size;
                throw std::out_of_range(oss.str());
            }
            const auto* offset_data = offset_tensor.data_ptr<std::int64_t>();
            for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
                const std::int64_t raw_offset = offset_data[seq_idx];
                if (raw_offset < 0) {
                    std::ostringstream oss;
                    oss << kOpName
                        << ": host_page_offsets must be non-negative (index="
                        << seq_idx << ", value=" << raw_offset << ')';
                    throw std::out_of_range(oss.str());
                }
                offsets[seq_idx] = static_cast<std::size_t>(raw_offset);
            }
            validated_offsets = std::move(offset_tensor);
        }

        auto validated_k_ptrs = ValidatePointerMatrix(
            std::move(k_device_ptrs_2d), "k_device_ptrs_2d", kOpName);

        std::optional<torch::Tensor> validated_v_ptrs;
        if (v_device_ptrs_2d.has_value()) {
            if constexpr (!kHasVCache) {
                throw std::invalid_argument(std::string(kOpName) +
                                            ": V cache is disabled");
            }
            auto tensor = ValidatePointerMatrix(
                std::move(*v_device_ptrs_2d), "v_device_ptrs_2d", kOpName);
            if (tensor.sizes() != validated_k_ptrs.sizes()) {
                std::ostringstream oss;
                oss << kOpName
                    << ": v_device_ptrs_2d must match k_device_ptrs_2d shape";
                throw std::invalid_argument(oss.str());
            }
            validated_v_ptrs = std::move(tensor);
        }

        std::vector<std::size_t> page_counts(batch_size, 0);
        std::vector<std::size_t> sequence_offsets(batch_size, 0);
        std::size_t total_columns = 0;
        std::size_t total_active_pages = 0;
        for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
            const std::int64_t active = active_page_counts[seq_idx];
            const std::int64_t total = total_pages_per_seq[seq_idx];
            if (active < 0) {
                std::ostringstream oss;
                oss << kOpName
                    << ": active_page_counts must be non-negative (index="
                    << seq_idx << ", value=" << active << ')';
                throw std::out_of_range(oss.str());
            }
            if (total < 0) {
                std::ostringstream oss;
                oss << kOpName
                    << ": total_pages_per_seq must be non-negative (index="
                    << seq_idx << ", value=" << total << ')';
                throw std::out_of_range(oss.str());
            }
            if (active > total) {
                std::ostringstream oss;
                oss << kOpName << ": active_page_counts[" << seq_idx
                    << "]=" << active << " exceeds total_pages_per_seq["
                    << seq_idx << "]=" << total;
                throw std::out_of_range(oss.str());
            }
            page_counts[seq_idx] = static_cast<std::size_t>(active);
            sequence_offsets[seq_idx] = total_columns;
            total_columns += static_cast<std::size_t>(total);
            total_active_pages += static_cast<std::size_t>(active);
        }

        const auto pointer_columns =
            static_cast<std::size_t>(validated_k_ptrs.size(1));
        if (pointer_columns != total_columns) {
            std::ostringstream oss;
            oss << kOpName << ": k_device_ptrs_2d columns (" << pointer_columns
                << ") must equal sum(total_pages_per_seq) (" << total_columns
                << ')';
            throw std::invalid_argument(oss.str());
        }

        if (batch_size == 0 ||
            (total_active_pages == 0 && !validated_offsets.has_value())) {
            return LaunchAsyncTask([] {});
        }

        const auto prep_start = std::chrono::high_resolution_clock::now();
        EnsureSequencesRegistered(sequence_ids);
        auto page_table = BuildPageTable(sequence_ids);

        for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
            const std::size_t offset = offsets[seq_idx];
            const std::size_t requested = page_counts[seq_idx];
            const auto available = page_table[seq_idx].size();
            if (offset > available || requested > available - offset) {
                std::ostringstream oss;
                oss << kOpName << ": requested page range [" << offset << ", "
                    << offset << " + " << requested
                    << ") exceeds host allocation " << available
                    << " for sequence " << sequence_ids[seq_idx];
                throw std::out_of_range(oss.str());
            }
            if (requested == 0) {
                page_table[seq_idx].clear();
            } else {
                page_table[seq_idx].resize(offset + requested);
            }
        }

        if (total_active_pages == 0) {
            return LaunchAsyncTask([] {});
        }

        return LaunchFlatHostPageTableLoadToDevice(
            std::move(page_table), std::move(sequence_offsets),
            total_active_pages, pointer_columns, std::move(validated_k_ptrs),
            std::move(validated_v_ptrs), std::move(tensors), kOpName,
            prep_start, std::move(validated_offsets));
    }

    KVAsyncTask AsyncLoadPrefixPagesToDevice(
        torch::Tensor host_page_ids, torch::Tensor active_page_counts,
        torch::Tensor k_device_ptrs,
        std::optional<torch::Tensor> v_device_ptrs = std::nullopt) {
        EnsureNotShutDown("AsyncLoadPrefixPagesToDevice");
        EnsureDeviceReady();
        constexpr std::string_view kOpName =
            "AsyncLoadPrefixPagesToDevice";

        auto validated_host_pages = ValidatePageIdTensor2D(
            std::move(host_page_ids), "host_page_ids", kOpName);
        const auto batch_size =
            static_cast<std::size_t>(validated_host_pages.size(0));

        auto validated_counts = ValidatePageCountTensor(
            std::move(active_page_counts), batch_size, kOpName);

        auto validated_k_ptrs = ValidatePointerTensor3D(
            std::move(k_device_ptrs), "k_device_ptrs", batch_size,
            kOpName);

        std::optional<torch::Tensor> validated_v_ptrs;
        if (v_device_ptrs.has_value()) {
            if constexpr (!kHasVCache) {
                throw std::invalid_argument(std::string(kOpName) +
                                            ": V cache is disabled");
            }
            auto tensor = ValidatePointerTensor3D(
                std::move(*v_device_ptrs), "v_device_ptrs", batch_size,
                kOpName);
            if (tensor.sizes() != validated_k_ptrs.sizes()) {
                std::ostringstream oss;
                oss << kOpName
                    << ": v_device_ptrs must match k_device_ptrs shape";
                throw std::invalid_argument(oss.str());
            }
            validated_v_ptrs = std::move(tensor);
        }

        if (batch_size == 0) {
            return LaunchAsyncTask([] {});
        }

        const auto prep_start = std::chrono::high_resolution_clock::now();
        auto page_counts = TensorToSizeVector(
            validated_counts, "active_page_counts", kOpName);
        auto page_table = TensorToPageTable(validated_host_pages, page_counts,
                                            kOpName);

        return LaunchHostPageTableLoadToDevice(
            std::move(page_table), page_counts, std::move(validated_k_ptrs),
            std::move(validated_v_ptrs), kOpName, prep_start);
    }

    std::byte* DataBase() { return backend_.DataBase(); }
    const std::byte* DataBase() const { return backend_.DataBase(); }

    void* KPagePtr(std::size_t layer_idx, std::int32_t page_idx) {
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kClassTag);
        return KPhysicalPagePtr(physical_layer_idx, page_idx);
    }

    const void* KPagePtr(std::size_t layer_idx, std::int32_t page_idx) const {
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kClassTag);
        return KPhysicalPagePtr(physical_layer_idx, page_idx);
    }

    template <bool Enabled = Layout::kHasVCache,
              typename = std::enable_if_t<Enabled>>
    void* VPagePtr(std::size_t layer_idx, std::int32_t page_idx) {
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kClassTag);
        return VPhysicalPagePtr(physical_layer_idx, page_idx);
    }

    template <bool Enabled = Layout::kHasVCache,
              typename = std::enable_if_t<Enabled>>
    const void* VPagePtr(std::size_t layer_idx, std::int32_t page_idx) const {
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kClassTag);
        return VPhysicalPagePtr(physical_layer_idx, page_idx);
    }

    [[nodiscard]] std::size_t ResolvePhysicalLayer(
        std::size_t logical_layer_idx, std::string_view context) const {
        if constexpr (LayerMapper::kMapped) {
            return static_cast<const LayerMapper&>(*this).Resolve(
                logical_layer_idx, geometry_, context);
        } else {
            geometry_.EnsureLayerBounds(logical_layer_idx, context);
            return logical_layer_idx;
        }
    }

    const HostPagedKVConfig& config() const { return config_; }
    const Layout& layout() const { return layout_; }
    HostPagedKVStats GetStats() const { return backend_.CollectStats(); }
    // O(table) walk under both region locks; see CollectAuditedStats.
    HostPagedKVStats GetAuditedStats() const {
        return backend_.CollectAuditedStats();
    }
    int device_index() const { return device_index_; }

    std::string DebugString() const {
        std::ostringstream oss;
        oss << "HostPagedKVWorkerView(mode=" << static_cast<int>(Mode)
            << ", has_v_cache=" << std::boolalpha << kHasVCache
            << ", device_index=" << device_index_
            << ", config=" << ToString(config_);
        if (pinned_registered_) {
            oss << ", pinned_base=" << pinned_base_
                << ", pinned_bytes=" << pinned_bytes_;
        } else {
            oss << ", pinned_base=null";
        }
        oss << ")";
        return oss.str();
    }

    std::vector<std::vector<std::int32_t>> BuildPageTable(
        const std::vector<std::int64_t>& sequence_ids) const {
        return page_table_.PagesBatch(sequence_ids);
    }

    std::pair<std::vector<void*>, std::optional<std::vector<void*>>>
    GetSequenceLayerPagePointers(
        std::int64_t sequence_id, std::size_t layer_idx,
        std::optional<std::size_t> max_tokens = std::nullopt) const {
        const std::size_t physical_layer_idx = ResolvePhysicalLayer(
            layer_idx, "HostPagedKVWorkerView::GetSequenceLayerPagePointers");
        std::optional<std::size_t> max_pages;
        if (max_tokens.has_value()) {
            max_pages = geometry_.RequiredPages(max_tokens.value());
        }
        auto page_indices = backend_.SequencePages(sequence_id, max_pages);
        std::vector<void*> k_ptrs;
        k_ptrs.reserve(page_indices.size());
        std::optional<std::vector<void*>> v_ptrs;
        if constexpr (Layout::kHasVCache) {
            v_ptrs.emplace();
            v_ptrs->reserve(page_indices.size());
        }
        std::byte* base = const_cast<std::byte*>(backend_.DataBase());
        for (std::int32_t page : page_indices) {
            void* k_ptr = static_cast<void*>(
                layout_.KPageAddress(base, physical_layer_idx, page));
            k_ptrs.emplace_back(k_ptr);
            // LogPageBytes("K", layer_idx, sequence_id, page, k_ptr,
            //              geometry_.KTokenBytes());
            if constexpr (Layout::kHasVCache) {
                void* v_ptr = static_cast<void*>(
                    layout_.VPageAddress(base, physical_layer_idx, page));
                v_ptrs->emplace_back(v_ptr);
                // LogPageBytes("V", layer_idx, sequence_id, page, v_ptr,
                //              geometry_.template VTokenBytes<true>());
            }
        }
        return {std::move(k_ptrs), std::move(v_ptrs)};
    }

    void RegisterSequences(const std::vector<std::int64_t>& sequence_ids) {
        if (sequence_ids.empty()) {
            return;
        }
        for (std::int64_t sequence_id : sequence_ids) {
            std::vector<std::int32_t> pages;
            try {
                pages = backend_.SequencePages(sequence_id, std::nullopt);
            } catch (const std::out_of_range&) {
                pages.clear();
            }
            page_table_.RegisterOrUpdate(sequence_id, std::move(pages));
        }
    }

    // Overwrite this view's LOCAL page table for a sequence without touching
    // the shared backend allocator. The G>1 host-KV mirror needs it: only the
    // serve-group leader registers / allocates in the per-node shared region,
    // so the other ranks of its group install the resulting page table here to
    // resolve their own reads of the same pages.
    void SetSequencePages(std::int64_t sequence_id,
                          std::vector<std::int32_t> page_ids) {
        page_table_.RegisterOrUpdate(sequence_id, std::move(page_ids));
    }

    void UnregisterSequence(std::int64_t sequence_id) {
        page_table_.Remove(sequence_id);
    }

    void UnregisterSequences(const std::vector<std::int64_t>& sequence_ids) {
        if (sequence_ids.empty()) {
            return;
        }
        std::for_each(sequence_ids.begin(), sequence_ids.end(),
                      [this](std::int64_t sequence_id) {
                          UnregisterSequence(sequence_id);
                      });
    }

    void ReleaseSequencePages(const std::vector<std::int64_t>& sequence_ids) {
        if (sequence_ids.empty()) {
            return;
        }
        std::unordered_set<std::int64_t> seen_ids;
        seen_ids.reserve(sequence_ids.size());
        for (std::int64_t sequence_id : sequence_ids) {
            if (!seen_ids.insert(sequence_id).second) {
                std::ostringstream oss;
                oss << "ReleaseSequencePages: duplicate sequence_id="
                    << sequence_id;
                throw std::runtime_error(oss.str());
            }
        }
        EnsureSequencesRegistered(sequence_ids);
        backend_.ReleaseSequences(sequence_ids);
        UnregisterSequences(sequence_ids);
    }

    std::vector<std::int32_t> ReleaseSequencePrefixPages(
        std::int64_t sequence_id, std::size_t num_pages) {
        if (num_pages == 0) {
            return {};
        }
        EnsureSequenceRegistered(sequence_id);
        const auto current_pages = page_table_.Pages(sequence_id);
        if (num_pages > current_pages.size()) {
            std::ostringstream oss;
            oss << "ReleaseSequencePrefixPages: cannot release " << num_pages
                << " prefix pages from sequence " << sequence_id
                << " with only " << current_pages.size()
                << " pages in the worker page table";
            throw std::out_of_range(oss.str());
        }
        auto released =
            backend_.ReleaseSequencePrefixPages(sequence_id, num_pages);
        const auto popped =
            page_table_.PopPrefixPages(sequence_id, num_pages);
        if (released.size() != popped.size()) {
            throw std::logic_error(
                "ReleaseSequencePrefixPages: backend/page-table size "
                "mismatch");
        }
        if (released != popped) {
            throw std::logic_error(
                "ReleaseSequencePrefixPages: backend/page-table page order "
                "mismatch");
        }
        return released;
    }

    std::vector<std::int32_t> RetainSequencePages(
        std::int64_t sequence_id,
        const std::vector<std::int32_t>& page_ids) {
        if (page_ids.empty()) {
            return {};
        }
        EnsureSequenceRegistered(sequence_id);
        return backend_.RetainSequencePages(sequence_id, page_ids);
    }

    void ReleaseResidentPages(const std::vector<std::int32_t>& page_ids) {
        backend_.ReleaseResidentPages(page_ids);
    }

    KVAsyncTask AsyncOffloadLayerKVToHost(
        std::size_t layer_idx, std::vector<std::int64_t> sequence_ids,
        torch::Tensor k_tensor, std::optional<torch::Tensor> v_tensor,
        // [B, S, H, D]
        SequenceLengths sequence_lengths,
        // Page-split only: fp32 per-token scales, [B, S].
        std::optional<torch::Tensor> scale_tensor = std::nullopt) {
        EnsureNotShutDown("AsyncOffloadLayerKVToHost");
        const std::size_t batch = sequence_ids.size();
        SequenceLengthVector raw_start_positions(batch, 0);
        return AsyncOffloadLayerKVRangeToHostImpl(
            layer_idx, std::move(sequence_ids), std::move(k_tensor),
            std::move(v_tensor), std::move(raw_start_positions),
            std::move(sequence_lengths), "AsyncOffloadLayerKVToHost",
            std::move(scale_tensor));
    }

    KVAsyncTask AsyncOffloadLayerKVRangeToHost(
        std::size_t layer_idx, std::vector<std::int64_t> sequence_ids,
        torch::Tensor k_tensor, std::optional<torch::Tensor> v_tensor,
        SequenceLengths raw_start_positions, SequenceLengths token_counts,
        // Page-split only: fp32 per-token scales, [B, S].
        std::optional<torch::Tensor> scale_tensor = std::nullopt) {
        EnsureNotShutDown("AsyncOffloadLayerKVRangeToHost");
        return AsyncOffloadLayerKVRangeToHostImpl(
            layer_idx, std::move(sequence_ids), std::move(k_tensor),
            std::move(v_tensor), std::move(raw_start_positions),
            std::move(token_counts), "AsyncOffloadLayerKVRangeToHost",
            std::move(scale_tensor));
    }

    KVAsyncTask AsyncOffloadPackedLayerKVToHost(
        std::size_t layer_idx, std::vector<std::int64_t> sequence_ids,
        torch::Tensor k_tensor, std::optional<torch::Tensor> v_tensor,
        // K: [sum(sequence_lengths), H, D]
        SequenceLengths sequence_lengths,
        // Page-split only: fp32 per-token scales, [sum(sequence_lengths)].
        std::optional<torch::Tensor> scale_tensor = std::nullopt) {
        EnsureNotShutDown("AsyncOffloadPackedLayerKVToHost");
        constexpr std::string_view kOpName =
            "AsyncOffloadPackedLayerKVToHost";
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kOpName);
        EnsureDeviceReady();
        const std::size_t batch = sequence_ids.size();
        const std::size_t total_tokens = ValidatePackedKTensorShape(k_tensor);
        ValidateSequenceLengthsInput(sequence_lengths, batch, kOpName);
        auto prepared_scales =
            PrepareScaleTensor(std::move(scale_tensor), total_tokens, kOpName);

        torch::Tensor prepared_k = k_tensor;
        std::optional<torch::Tensor> prepared_v;
        if (v_tensor.has_value()) {
            if constexpr (kHasVCache) {
                ValidatePackedVTensorShape(*v_tensor, total_tokens);
                prepared_v = *v_tensor;
            } else {
                throw std::invalid_argument(
                    "V tensor provided but V cache is disabled");
            }
        }

        std::vector<std::size_t> packed_lengths;
        packed_lengths.reserve(batch);
        std::size_t resolved_tokens = 0;
        for (std::size_t batch_idx = 0; batch_idx < batch; ++batch_idx) {
            const std::size_t length = ResolveSequenceLength(
                sequence_lengths, batch_idx, sequence_ids[batch_idx],
                total_tokens, kOpName);
            if (length > total_tokens - resolved_tokens) {
                throw std::invalid_argument(
                    "AsyncOffloadPackedLayerKVToHost: sequence lengths exceed "
                    "the packed tensor token dimension");
            }
            resolved_tokens += length;
            packed_lengths.push_back(length);
        }
        if (resolved_tokens != total_tokens) {
            std::ostringstream oss;
            oss << kOpName << ": sum(sequence_lengths) (" << resolved_tokens
                << ") must equal packed tensor token dimension (" << total_tokens
                << ")";
            throw std::invalid_argument(oss.str());
        }
        if (batch == 0) {
            return LaunchAsyncTask([] {});
        }

        auto producer_event = RecordProducerEvent();

        std::vector<std::vector<std::int32_t>> per_seq_pages(sequence_ids.size());
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            if (packed_lengths[i] == 0) {
                continue;
            }
            per_seq_pages[i] = page_table_.Pages(sequence_ids[i]);
        }

        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kDeviceToHost),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_, layout = layout_, geometry = geometry_,
            host_base = backend_.DataBase(), physical_layer_idx,
            sequence_ids = std::move(sequence_ids),
            per_seq_pages = std::move(per_seq_pages),
            packed_lengths = std::move(packed_lengths), prepared_k, prepared_v,
            prepared_scales, producer_event, kOpName]() {
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            worker_detail::ScopedCudaEvent done_event(logger);
            const auto cuda_stream = copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            drain_guard.track(
                std::make_shared<decltype(prepared_k)>(prepared_k));
            drain_guard.track(
                std::make_shared<decltype(prepared_v)>(prepared_v));
            drain_guard.track(
                std::make_shared<decltype(prepared_scales)>(prepared_scales));
            WaitForProducerEvent(cuda_stream, *producer_event);

            const auto* k_base =
                static_cast<const std::byte*>(prepared_k.data_ptr());
            const std::size_t k_token_bytes = geometry.KDataTokenBytes();
            const std::size_t scale_token_bytes = geometry.ScaleTokenBytes();
            const std::byte* scale_base =
                prepared_scales.has_value()
                    ? static_cast<const std::byte*>(
                          prepared_scales->data_ptr())
                    : nullptr;

            const std::byte* v_base = nullptr;
            std::size_t v_token_bytes = 0;
            if (prepared_v.has_value()) {
                if constexpr (kHasVCache) {
                    v_base =
                        static_cast<const std::byte*>(prepared_v->data_ptr());
                    v_token_bytes =
                        geometry.template VTokenBytes<kHasVCache>();
                }
            }

            std::size_t packed_token_offset = 0;
            for (std::size_t batch_idx = 0; batch_idx < sequence_ids.size();
                 ++batch_idx) {
                const std::size_t tokens_to_copy = packed_lengths[batch_idx];
                if (tokens_to_copy == 0) {
                    continue;
                }
                const auto& pages = per_seq_pages[batch_idx];
                geometry.ValidatePageCapacity(pages, tokens_to_copy, kOpName);
                const auto* seq_k_src =
                    k_base + packed_token_offset * k_token_bytes;
                const std::byte* seq_scale_src =
                    scale_base == nullptr
                        ? nullptr
                        : scale_base + packed_token_offset * scale_token_bytes;

                ForEachPageChunk(geometry.PageSizeTokens(),
                    pages, 0, tokens_to_copy,
                    [&](std::int32_t page_idx, std::size_t page_offset_tokens,
                        std::size_t chunk_tokens,
                        std::size_t relative_token_offset) {
                        std::byte* dst = layout.KDataTokenAddress(
                            host_base, physical_layer_idx, page_idx,
                            page_offset_tokens);
                        const std::byte* src =
                            seq_k_src + relative_token_offset * k_token_bytes;
                        drain_guard.arm();
                        EnqueueCopy(src, dst, chunk_tokens * k_token_bytes,
                                    CopyDirection::kDeviceToHost, cuda_stream);
                        if (seq_scale_src != nullptr) {
                            // Second region of the same page: the chunk's
                            // tokens are contiguous there too, so one more
                            // flat copy per chunk covers the scales.
                            std::byte* scale_dst = layout.ScaleTokenAddress(
                                host_base, physical_layer_idx, page_idx,
                                page_offset_tokens);
                            const std::byte* scale_src =
                                seq_scale_src +
                                relative_token_offset * scale_token_bytes;
                            EnqueueCopy(scale_src, scale_dst,
                                        chunk_tokens * scale_token_bytes,
                                        CopyDirection::kDeviceToHost,
                                        cuda_stream);
                        }
                    });
                if constexpr (kHasVCache) {
                    if (v_base != nullptr) {
                        const auto* seq_v_src =
                            v_base + packed_token_offset * v_token_bytes;
                        ForEachPageChunk(geometry.PageSizeTokens(),
                            pages, 0, tokens_to_copy,
                            [&](std::int32_t page_idx,
                                std::size_t page_offset_tokens,
                                std::size_t chunk_tokens,
                                std::size_t relative_token_offset) {
                                std::byte* dst =
                                    layout.template VPageAddress<>(
                                        host_base, physical_layer_idx,
                                        page_idx) +
                                    page_offset_tokens * v_token_bytes;
                                const std::byte* src =
                                    seq_v_src +
                                    relative_token_offset * v_token_bytes;
                                EnqueueCopy(
                                    src, dst, chunk_tokens * v_token_bytes,
                                    CopyDirection::kDeviceToHost, cuda_stream);
                            });
                    }
                }
                packed_token_offset += tokens_to_copy;
            }

            SynchronizeWithEvent(cuda_stream, done_event, drain_guard);
        });
    }

    KVAsyncTask AsyncAppendDecodeKVToHost(
        std::size_t layer_idx, std::vector<std::int64_t> sequence_ids,
        torch::Tensor k_tensor, std::optional<torch::Tensor> v_tensor,
        SequenceLengths sequence_lengths,
        // Page-split only: fp32 per-token scales, B*S values.
        std::optional<torch::Tensor> scale_tensor = std::nullopt) {
        EnsureNotShutDown("AsyncAppendDecodeKVToHost");
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, "AsyncAppendDecodeKVToHost");
        EnsureDeviceReady();
        const std::size_t batch = sequence_ids.size();
        if (batch == 0) {
            return LaunchAsyncTask([] {});
        }
        const std::size_t tokens_per_sequence =
            ValidateKTensorShape(k_tensor, batch);
        ValidateSequenceLengthsInput(sequence_lengths, batch,
                                     "AsyncAppendDecodeKVToHost");
        auto prepared_scales = PrepareScaleTensor(
            std::move(scale_tensor), batch * tokens_per_sequence,
            "AsyncAppendDecodeKVToHost");
        torch::Tensor prepared_k = k_tensor;
        std::optional<torch::Tensor> prepared_v;
        if (v_tensor.has_value()) {
            if constexpr (kHasVCache) {
                ValidateVTensorShape(*v_tensor, batch, tokens_per_sequence);
                prepared_v = *v_tensor;
            } else {
                throw std::invalid_argument(
                    "V tensor provided but V cache is disabled");
            }
        }

        if (tokens_per_sequence != 1) {
            throw std::invalid_argument(
                "AsyncAppendDecodeKVToHost expects tensors with a single token "
                "per sequence");
        }
        auto producer_event = RecordProducerEvent();

        std::vector<std::vector<std::int32_t>> per_seq_pages(sequence_ids.size());
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            per_seq_pages[i] = page_table_.Pages(sequence_ids[i]);
        }

        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kDeviceToHost),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_, layout = layout_, geometry = geometry_,
            host_base = backend_.DataBase(), physical_layer_idx,
            sequence_ids = std::move(sequence_ids),
            per_seq_pages = std::move(per_seq_pages),
            sequence_lengths = std::move(sequence_lengths),
            prepared_k, prepared_v, prepared_scales,
            producer_event]() mutable {
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            worker_detail::ScopedCudaEvent done_event(logger);
            const auto cuda_stream = copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            drain_guard.track(
                std::make_shared<decltype(prepared_k)>(prepared_k));
            drain_guard.track(
                std::make_shared<decltype(prepared_v)>(prepared_v));
            drain_guard.track(
                std::make_shared<decltype(prepared_scales)>(prepared_scales));
            WaitForProducerEvent(cuda_stream, *producer_event);

            const auto* k_base =
                static_cast<const std::byte*>(prepared_k.data_ptr());
            const std::size_t k_token_bytes = geometry.KDataTokenBytes();
            const std::size_t k_seq_stride = k_token_bytes;
            const std::size_t scale_token_bytes = geometry.ScaleTokenBytes();
            const std::byte* scale_base =
                prepared_scales.has_value()
                    ? static_cast<const std::byte*>(
                          prepared_scales->data_ptr())
                    : nullptr;

            const std::byte* v_base = nullptr;
            std::size_t v_token_bytes = 0;
            std::size_t v_seq_stride = 0;
            if (prepared_v.has_value()) {
                if constexpr (kHasVCache) {
                    v_base =
                        static_cast<const std::byte*>(prepared_v->data_ptr());
                    v_token_bytes =
                        geometry.template VTokenBytes<kHasVCache>();
                    v_seq_stride = v_token_bytes;
                }
            }


            for (std::size_t batch_idx = 0; batch_idx < sequence_ids.size();
                 ++batch_idx) {
                const std::int64_t sequence_id = sequence_ids[batch_idx];
                const std::size_t start_token = ResolveSequenceLength(
                    sequence_lengths, batch_idx, sequence_id, std::nullopt,
                    "AsyncAppendDecodeKVToHost");
                const auto& pages = per_seq_pages[batch_idx];
                geometry.ValidatePageCapacity(pages, start_token + 1,
                                               "AsyncAppendDecodeKVToHost");

                const auto location =
                    ResolvePageLocation(geometry.PageSizeTokens(), pages,
                                        sequence_id, start_token,
                                        "AsyncAppendDecodeKVToHost");

                const auto* seq_k_src = k_base + batch_idx * k_seq_stride;
                std::byte* k_dst = layout.KDataTokenAddress(
                    host_base, physical_layer_idx, location.page_idx,
                    location.page_offset_tokens);
                drain_guard.arm();
                EnqueueCopy(seq_k_src, k_dst, k_token_bytes,
                            CopyDirection::kDeviceToHost, cuda_stream);

                if (scale_base != nullptr) {
                    const auto* seq_scale_src =
                        scale_base + batch_idx * scale_token_bytes;
                    std::byte* scale_dst = layout.ScaleTokenAddress(
                        host_base, physical_layer_idx, location.page_idx,
                        location.page_offset_tokens);
                    EnqueueCopy(seq_scale_src, scale_dst, scale_token_bytes,
                                CopyDirection::kDeviceToHost, cuda_stream);
                }

                if constexpr (kHasVCache) {
                    if (v_base != nullptr) {
                        const auto* seq_v_src =
                            v_base + batch_idx * v_seq_stride;
                        std::byte* v_dst =
                            layout.template VPageAddress<>(
                                host_base, physical_layer_idx,
                                location.page_idx) +
                            location.page_offset_tokens * v_token_bytes;
                        EnqueueCopy(seq_v_src, v_dst, v_token_bytes,
                                    CopyDirection::kDeviceToHost, cuda_stream);
                    }
                }
            }

            SynchronizeWithEvent(cuda_stream, done_event, drain_guard);
        });
    }

    // ================================================================
    // Batched decode KV offload — one UVA kernel launch for all
    // (layer × seq) token writes instead of 1248 cudaMemcpyAsync.
    // ================================================================

    struct BatchedKVEntry {
        std::size_t layer_idx;
        torch::Tensor k_tensor;
        std::optional<torch::Tensor> v_tensor;
        // Page-split only: fp32 per-token scales, one per sequence.
        std::optional<torch::Tensor> scale_tensor;
    };

    /**
     * Collapse all per-(layer × seq) host-KV appends for this decode step
     * into coalesced copy-engine DMA issued directly on the calling thread:
     *   - zero SM-based UVA copy kernels (zero compute-stream / PCIe-coherency
     *     contention with concurrent decode CUDA graphs)
     *   - zero std::async OS thread spawns and zero background CUDA calls
     *     competing with cudaGraphLaunch on the CUDA driver context lock
     *   - pooled pinned host staging buffer + pooled CUDA events
     *   - CPU scatter from pinned staging into host KV pages on completion
     */
    KVAsyncTask AsyncAppendDecodeKVToHostBatchedKernel(
        std::vector<BatchedKVEntry> entries,
        std::vector<std::int64_t> sequence_ids,
        SequenceLengths sequence_lengths) {
        EnsureNotShutDown("AsyncAppendDecodeKVToHostBatchedKernel");
        if (entries.empty() || sequence_ids.empty()) {
            return KVAsyncTask{};
        }
        EnsureDeviceReady();
        constexpr std::string_view op_name =
            "AsyncAppendDecodeKVToHostBatchedKernel";
        const std::size_t batch = sequence_ids.size();

        bool has_v = false;
        for (auto& entry : entries) {
            entry.layer_idx = ResolvePhysicalLayer(entry.layer_idx, op_name);
            const std::size_t entry_width =
                ValidateKTensorShape(entry.k_tensor, batch);
            if (entry_width != 1) {
                throw std::invalid_argument(
                    "single-token append expects 1 token per sequence");
            }
            if (entry.v_tensor.has_value()) {
                if constexpr (kHasVCache) {
                    ValidateVTensorShape(*entry.v_tensor, batch, 1);
                    if (entry.v_tensor->scalar_type() !=
                        entry.k_tensor.scalar_type()) {
                        throw std::invalid_argument(
                            "decode V dtype must match K dtype");
                    }
                    has_v = true;
                } else {
                    throw std::invalid_argument(
                        "V tensor provided but V cache is disabled");
                }
            }
            entry.scale_tensor = PrepareScaleTensor(
                std::move(entry.scale_tensor), batch, op_name);
            if (geometry_.IsPageSplit() &&
                entry.k_tensor.scalar_type() != torch::kFloat8_e4m3fn &&
                entry.k_tensor.scalar_type() != torch::kUInt8) {
                throw std::invalid_argument(
                    "page-split K must be FP8 e4m3 or its uint8 byte carrier");
            }
        }
        if (has_v) {
            for (const auto& entry : entries) {
                if (!entry.v_tensor.has_value()) {
                    throw std::invalid_argument(
                        "all entries must provide V when any entry provides V");
                }
            }
        }
        ValidateSequenceLengthsInput(sequence_lengths, batch, op_name);

        // Resolve per-seq page locations ONCE (shared across all layers).
        struct SeqLoc {
            std::int32_t page_idx;
            std::size_t page_offset_tokens;
        };
        std::vector<SeqLoc> seq_locs(batch);
        const std::size_t page_size_tokens = geometry_.PageSizeTokens();
        for (std::size_t b = 0; b < batch; ++b) {
            const auto sid = sequence_ids[b];
            const auto seq_len = ResolveSequenceLength(
                sequence_lengths, b, sid, std::nullopt, op_name);
            const auto pages = page_table_.Pages(sid);
            geometry_.ValidatePageCapacity(pages, seq_len + 1, op_name);
            const std::size_t page_slot = seq_len / page_size_tokens;
            const std::int32_t page_idx = pages[page_slot];
            geometry_.EnsurePageBounds(page_idx, op_name);
            seq_locs[b] = {page_idx, seq_len % page_size_tokens};
        }

        const std::size_t k_token_bytes = geometry_.KDataTokenBytes();
        std::size_t v_token_bytes = 0;
        if constexpr (kHasVCache) {
            v_token_bytes = geometry_.template VTokenBytes<kHasVCache>();
        }
        const std::size_t scale_token_bytes = geometry_.ScaleTokenBytes();
        const std::size_t num_entries = entries.size();
        const std::size_t k_layer_bytes = batch * k_token_bytes;
        const std::size_t v_layer_bytes = has_v ? batch * v_token_bytes : 0;
        const bool has_scales = geometry_.IsPageSplit();
        const std::size_t scale_layer_bytes =
            has_scales ? batch * scale_token_bytes : 0;

        const std::size_t total_k_bytes = num_entries * k_layer_bytes;
        const std::size_t total_v_bytes = num_entries * v_layer_bytes;
        const std::size_t total_scale_bytes = num_entries * scale_layer_bytes;
        const std::size_t total_bytes =
            total_k_bytes + total_v_bytes + total_scale_bytes;

        auto slot = decode_staging_pool_->Acquire();
        slot->EnsureCapacity(total_bytes);

        auto* pinned_base = static_cast<std::byte*>(slot->pinned_buf);
        auto* k_pinned = pinned_base;
        auto* v_pinned = pinned_base + total_k_bytes;
        auto* s_pinned = v_pinned + total_v_bytes;

        {
            c10::cuda::OptionalCUDAGuard device_guard(device_index_);
            const auto producer_stream =
                at::cuda::getCurrentCUDAStream(device_index_).stream();
            const auto cuda_stream =
                CopyStreamHandle(CopyDirection::kDeviceToHost).stream();
            CUDA_CHECK(cudaEventRecord(slot->producer_event, producer_stream));
            CUDA_CHECK(
                cudaStreamWaitEvent(cuda_stream, slot->producer_event, 0));

            worker_detail::EnqueueCoalescedD2H(
                num_entries, k_layer_bytes, k_pinned, cuda_stream,
                [&](std::size_t li) -> const std::byte* {
                    return static_cast<const std::byte*>(
                        entries[li].k_tensor.data_ptr());
                });

            if constexpr (kHasVCache) {
                if (has_v) {
                    worker_detail::EnqueueCoalescedD2H(
                        num_entries, v_layer_bytes, v_pinned, cuda_stream,
                        [&](std::size_t li) -> const std::byte* {
                            return static_cast<const std::byte*>(
                                entries[li].v_tensor->data_ptr());
                        });
                }
            }

            if (has_scales) {
                worker_detail::EnqueueCoalescedD2H(
                    num_entries, scale_layer_bytes, s_pinned, cuda_stream,
                    [&](std::size_t li) -> const std::byte* {
                        return static_cast<const std::byte*>(
                            entries[li].scale_tensor->data_ptr());
                    });
            }

            CUDA_CHECK(cudaEventRecord(slot->done_event, cuda_stream));
        }

        std::vector<std::size_t> layer_indices;
        layer_indices.reserve(num_entries);
        std::vector<torch::Tensor> gpu_refs;
        gpu_refs.reserve(num_entries *
                         (1 + (has_v ? 1 : 0) + (has_scales ? 1 : 0)));
        for (auto& e : entries) {
            layer_indices.push_back(e.layer_idx);
            gpu_refs.push_back(std::move(e.k_tensor));
            if (e.v_tensor.has_value()) {
                gpu_refs.push_back(std::move(*e.v_tensor));
            }
            if (e.scale_tensor.has_value()) {
                gpu_refs.push_back(std::move(*e.scale_tensor));
            }
        }

        class DecodeKVScatterCompletion final
            : public worker_detail::AsyncTaskCompletion {
           public:
            DecodeKVScatterCompletion(
                std::weak_ptr<worker_detail::DecodeDmaStagingPool> pool,
                std::unique_ptr<worker_detail::DecodeDmaStagingPool::Slot> slot,
                int device_index,
                std::shared_ptr<HostPagedKVBackend> backend_owner,
                std::shared_ptr<worker_detail::PinnedHostMapping> host_mapping,
                std::byte* host_base, Layout layout,
                std::vector<std::size_t> layer_indices,
                std::vector<SeqLoc> seq_locs,
                std::vector<torch::Tensor> gpu_refs,
                std::size_t k_token_bytes, std::size_t v_token_bytes,
                std::size_t scale_token_bytes, std::size_t total_k_bytes,
                std::size_t total_v_bytes, bool has_v, bool has_scales)
                : pool_(std::move(pool)),
                  slot_(std::move(slot)),
                  device_index_(device_index),
                  backend_owner_(std::move(backend_owner)),
                  host_mapping_(std::move(host_mapping)),
                  host_base_(host_base),
                  layout_(std::move(layout)),
                  layer_indices_(std::move(layer_indices)),
                  seq_locs_(std::move(seq_locs)),
                  gpu_refs_(std::move(gpu_refs)),
                  k_token_bytes_(k_token_bytes),
                  v_token_bytes_(v_token_bytes),
                  scale_token_bytes_(scale_token_bytes),
                  total_k_bytes_(total_k_bytes),
                  total_v_bytes_(total_v_bytes),
                  has_v_(has_v),
                  has_scales_(has_scales) {}

            ~DecodeKVScatterCompletion() override {
                std::lock_guard<std::mutex> lock(mu_);
                if (!finalized_ && slot_ != nullptr) {
                    try {
                        c10::cuda::OptionalCUDAGuard guard(device_index_);
                        cudaEventSynchronize(slot_->done_event);
                    } catch (...) {
                    }
                    gpu_refs_.clear();
                    ReleaseSlotLocked();
                    finalized_ = true;
                }
            }

            bool Done() override {
                std::lock_guard<std::mutex> lock(mu_);
                if (finalized_) {
                    return true;
                }
                c10::cuda::OptionalCUDAGuard guard(device_index_);
                const cudaError_t status = cudaEventQuery(slot_->done_event);
                if (status == cudaErrorNotReady) {
                    return false;
                }
                if (status != cudaSuccess) {
                    ReleaseSlotLocked();
                    gpu_refs_.clear();
                    finalized_ = true;
                    CUDA_CHECK(status);
                }
                ScatterAndReleaseLocked();
                return true;
            }

            void Wait() override {
                std::lock_guard<std::mutex> lock(mu_);
                if (finalized_) {
                    return;
                }
                try {
                    c10::cuda::OptionalCUDAGuard guard(device_index_);
                    CUDA_CHECK(cudaEventSynchronize(slot_->done_event));
                } catch (...) {
                    gpu_refs_.clear();
                    ReleaseSlotLocked();
                    finalized_ = true;
                    throw;
                }
                ScatterAndReleaseLocked();
            }

           private:
            void ReleaseSlotLocked() noexcept {
                if (slot_ == nullptr) {
                    return;
                }
                if (auto pool = pool_.lock()) {
                    pool->Release(std::move(slot_));
                } else {
                    slot_.reset();
                }
            }

            void ScatterAndReleaseLocked() {
                gpu_refs_.clear();
                const auto* pinned_base =
                    static_cast<const std::byte*>(slot_->pinned_buf);
                const auto* k_src_base = pinned_base;
                const auto* v_src_base = pinned_base + total_k_bytes_;
                const auto* s_src_base = v_src_base + total_v_bytes_;
                const std::size_t batch = seq_locs_.size();
                const std::size_t num_layers = layer_indices_.size();

                for (std::size_t li = 0; li < num_layers; ++li) {
                    const std::size_t layer_idx = layer_indices_[li];
                    const auto* k_layer_src =
                        k_src_base + li * batch * k_token_bytes_;
                    const auto* v_layer_src =
                        v_src_base + li * batch * v_token_bytes_;
                    const auto* s_layer_src =
                        s_src_base + li * batch * scale_token_bytes_;
                    for (std::size_t b = 0; b < batch; ++b) {
                        const auto& loc = seq_locs_[b];
                        std::byte* k_dst = layout_.KDataTokenAddress(
                            host_base_, layer_idx, loc.page_idx,
                            loc.page_offset_tokens);
                        std::memcpy(k_dst, k_layer_src + b * k_token_bytes_,
                                    k_token_bytes_);
                        if (has_scales_) {
                            std::byte* s_dst = layout_.ScaleTokenAddress(
                                host_base_, layer_idx, loc.page_idx,
                                loc.page_offset_tokens);
                            std::memcpy(s_dst,
                                        s_layer_src + b * scale_token_bytes_,
                                        scale_token_bytes_);
                        }
                        if constexpr (kHasVCache) {
                            if (has_v_) {
                                std::byte* v_dst =
                                    layout_.template VPageAddress<>(
                                        host_base_, layer_idx,
                                        static_cast<std::size_t>(
                                            loc.page_idx)) +
                                    loc.page_offset_tokens * v_token_bytes_;
                                std::memcpy(
                                    v_dst, v_layer_src + b * v_token_bytes_,
                                    v_token_bytes_);
                            }
                        }
                    }
                }
                ReleaseSlotLocked();
                finalized_ = true;
            }

            std::mutex mu_;
            bool finalized_ = false;
            std::weak_ptr<worker_detail::DecodeDmaStagingPool> pool_;
            std::unique_ptr<worker_detail::DecodeDmaStagingPool::Slot> slot_;
            int device_index_ = -1;
            std::shared_ptr<HostPagedKVBackend> backend_owner_;
            std::shared_ptr<worker_detail::PinnedHostMapping> host_mapping_;
            std::byte* host_base_ = nullptr;
            Layout layout_;
            std::vector<std::size_t> layer_indices_;
            std::vector<SeqLoc> seq_locs_;
            std::vector<torch::Tensor> gpu_refs_;
            std::size_t k_token_bytes_ = 0;
            std::size_t v_token_bytes_ = 0;
            std::size_t scale_token_bytes_ = 0;
            std::size_t total_k_bytes_ = 0;
            std::size_t total_v_bytes_ = 0;
            bool has_v_ = false;
            bool has_scales_ = false;
        };

        auto completion = std::make_shared<DecodeKVScatterCompletion>(
            decode_staging_pool_, std::move(slot), device_index_,
            backend_owner_, pinned_mapping_, backend_.DataBase(), layout_,
            std::move(layer_indices), std::move(seq_locs), std::move(gpu_refs),
            k_token_bytes, v_token_bytes, scale_token_bytes, total_k_bytes,
            total_v_bytes, has_v, has_scales);
        const std::uint64_t id =
            task_id_counter_.fetch_add(1, std::memory_order_relaxed) + 1;
        return KVAsyncTask{id, std::move(completion)};
    }

    KVAsyncTask AsyncAppendDecodeKVToHostVariableCountBatchedKernel(
        std::vector<BatchedKVEntry> entries,
        std::vector<std::int64_t> sequence_ids,
        std::vector<std::int64_t> raw_start_positions,
        std::vector<std::int64_t> token_counts) {
        EnsureNotShutDown("AsyncAppendDecodeKVToHostVariableCountBatchedKernel");
        if (raw_start_positions.size() != sequence_ids.size() ||
            token_counts.size() != sequence_ids.size()) {
            throw std::invalid_argument(
                "raw_start_positions/token_counts must match sequence_ids");
        }
        std::unordered_set<std::int64_t> active_ids;
        SequenceLengthVector starts, counts;
        starts.reserve(sequence_ids.size());
        counts.reserve(sequence_ids.size());
        for (std::size_t b = 0; b < sequence_ids.size(); ++b) {
            if (raw_start_positions[b] < 0 || token_counts[b] < 0) {
                throw std::invalid_argument(
                    "raw_start_positions/token_counts must be non-negative");
            }
            if (token_counts[b] > 0 && !active_ids.insert(sequence_ids[b]).second) {
                throw std::invalid_argument("active sequence_ids must be unique");
            }
            starts.push_back(static_cast<std::size_t>(raw_start_positions[b]));
            counts.push_back(static_cast<std::size_t>(token_counts[b]));
        }
        return AsyncAppendDecodeKVToHostBatchedImpl(
            std::move(entries), std::move(sequence_ids), std::move(starts),
            std::move(counts), std::nullopt);
    }

   private:
    KVAsyncTask AsyncAppendDecodeKVToHostBatchedImpl(
        std::vector<BatchedKVEntry> entries,
        std::vector<std::int64_t> sequence_ids,
        SequenceLengths raw_start_positions, SequenceLengths token_counts,
        std::optional<std::size_t> required_width) {
        EnsureNotShutDown("AsyncAppendDecodeKVToHostBatchedImpl");
        constexpr std::string_view op_name = "AsyncAppendDecodeKVToHostBatched";
        const std::size_t batch = sequence_ids.size();
        ValidateSequenceLengthsInput(raw_start_positions, batch, op_name);
        ValidateSequenceLengthsInput(token_counts, batch, op_name);
        if (entries.empty()) {
            for (std::size_t b = 0; b < batch; ++b) {
                if (ResolveSequenceLength(token_counts, b, sequence_ids[b],
                                          std::nullopt, op_name) != 0 &&
                    !required_width.has_value()) {
                    throw std::invalid_argument(
                        "nonzero token_counts require at least one layer entry");
                }
            }
            return LaunchAsyncTask([] {});
        }
        EnsureDeviceReady();
        std::size_t width = 0;
        for (auto& entry : entries) {
            entry.layer_idx = ResolvePhysicalLayer(entry.layer_idx, op_name);
            const std::size_t entry_width =
                ValidateKTensorShape(entry.k_tensor, batch);
            if (entry_width == 0 || (width != 0 && entry_width != width) ||
                (required_width.has_value() && entry_width != *required_width)) {
                throw std::invalid_argument(
                    "batched decode entries require a common positive token width; "
                    "single-token append expects 1 token per sequence");
            }
            width = entry_width;
            // ValidateKTensorShape already matched the element size and head
            // dimensions to the host layout. Only MLA carries packed records.
            if (!required_width.has_value() && !geometry_.IsPageSplit() &&
                entry.k_tensor.scalar_type() != torch::kBFloat16 &&
                (kHasVCache || entry.k_tensor.scalar_type() != torch::kUInt8)) {
                throw std::invalid_argument(
                    "primary decode K must be BF16 or packed uint8 (MLA only)");
            }
            if constexpr (kHasVCache) {
                if (!required_width.has_value() && !entry.v_tensor.has_value()) {
                    throw std::invalid_argument(
                        "variable-count decode append requires V for a K/V cache");
                }
            }
            if (entry.v_tensor.has_value()) {
                if constexpr (kHasVCache) {
                    ValidateVTensorShape(*entry.v_tensor, batch, width);
                    if (entry.v_tensor->scalar_type() != entry.k_tensor.scalar_type()) {
                        throw std::invalid_argument("decode V dtype must match K dtype");
                    }
                } else {
                    throw std::invalid_argument(
                        "V tensor provided but V cache is disabled");
                }
            }
            entry.scale_tensor = PrepareScaleTensor(
                std::move(entry.scale_tensor), batch * width, op_name);
            if (geometry_.IsPageSplit() &&
                entry.k_tensor.scalar_type() != torch::kFloat8_e4m3fn &&
                entry.k_tensor.scalar_type() != torch::kUInt8) {
                throw std::invalid_argument(
                    "page-split K must be FP8 e4m3 or its uint8 byte carrier");
            }
        }

        struct Chunk {
            std::size_t row;
            std::int32_t page;
            std::size_t offset;
            std::size_t tokens;
            std::size_t source_offset;
        };
        std::vector<Chunk> chunks;
        for (std::size_t b = 0; b < batch; ++b) {
            const auto sid = sequence_ids[b];
            const auto start = ResolveSequenceLength(
                raw_start_positions, b, sid, std::nullopt, op_name);
            const auto count = ResolveSequenceLength(
                token_counts, b, sid, width, op_name);
            if (count == 0) {
                continue;  // Finished rows need no live page-table entry.
            }
            if (start > std::numeric_limits<std::size_t>::max() - count) {
                throw std::out_of_range("batched decode raw range overflows size_t");
            }
            const auto pages = page_table_.Pages(sid);
            geometry_.ValidatePageCapacity(pages, start + count, op_name);
            ForEachPageChunk(geometry_.PageSizeTokens(), pages, start, count,
                [&](std::int32_t page, std::size_t offset,
                    std::size_t tokens, std::size_t relative) {
                    geometry_.EnsurePageBounds(page, op_name);
                    chunks.push_back({b, page, offset, tokens, relative});
                });
        }
        if (chunks.empty()) {
            return LaunchAsyncTask([] {});
        }
        std::size_t fields = 0;
        for (const auto& entry : entries) {
            fields += 1 + entry.v_tensor.has_value() +
                      entry.scale_tensor.has_value();
        }
        if (fields > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                         chunks.size()) {
            throw std::overflow_error("too many batched decode copy descriptors");
        }
        const std::size_t capacity = fields * chunks.size();
        // Lease 4 * capacity int64s from the pinned pointer pool to hold
        // src_host, dst_host, and per-descriptor copy_sizes (3 * capacity).
        std::shared_ptr<worker_detail::PinnedPointerSlotLease> pointer_lease =
            AcquirePinnedPointerSlots(2, capacity);
        auto* slots = pointer_lease->slot->tensor.data_ptr<std::int64_t>();
        auto** src_host = reinterpret_cast<uint8_t**>(slots);
        auto** dst_host = src_host + capacity;
        auto* copy_sizes = slots + 2 * capacity;
        std::size_t index = 0;
        const std::size_t k_bytes = geometry_.KDataTokenBytes();
        const std::size_t scale_bytes = geometry_.ScaleTokenBytes();
        std::byte* host_base = backend_.DataBase();
        const auto emit = [&](const torch::Tensor& tensor, const Chunk& chunk,
                              std::size_t token_bytes, std::byte* destination) {
            const std::size_t bytes = chunk.tokens * token_bytes;
            if (bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
                throw std::overflow_error("batched decode copy size overflows int64");
            }
            src_host[index] = static_cast<uint8_t*>(tensor.data_ptr()) +
                (chunk.row * width + chunk.source_offset) * token_bytes;
            dst_host[index] = reinterpret_cast<uint8_t*>(destination);
            copy_sizes[index++] = static_cast<std::int64_t>(bytes);
        };
        for (const auto& entry : entries) {
            for (const auto& chunk : chunks) {
                emit(entry.k_tensor, chunk, k_bytes,
                     layout_.KDataTokenAddress(host_base, entry.layer_idx,
                                               chunk.page, chunk.offset));
                if (entry.scale_tensor.has_value()) {
                    emit(*entry.scale_tensor, chunk, scale_bytes,
                         layout_.ScaleTokenAddress(host_base, entry.layer_idx,
                                                   chunk.page, chunk.offset));
                }
                if constexpr (kHasVCache) {
                    if (entry.v_tensor.has_value()) {
                        const auto v_bytes = geometry_.template VTokenBytes<kHasVCache>();
                        emit(*entry.v_tensor, chunk, v_bytes,
                             layout_.template VPageAddress<>(
                                 host_base, entry.layer_idx, chunk.page) +
                                 chunk.offset * v_bytes);
                    }
                }
            }
        }
        // Record on the issuing thread after any scale/source preparation.
        auto producer_event = RecordProducerEvent();
        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kDeviceToHost),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_,
            event_pool = event_pool_,
            pointer_lease = std::move(pointer_lease),
            entries = std::move(entries), src_host,
            dst_host, copy_sizes, capacity,
            producer_event]() mutable {
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            auto done_event = event_pool != nullptr
                                  ? event_pool->Acquire()
                                  : std::make_shared<worker_detail::ScopedCudaEvent>(
                                        logger);
            const auto cuda_stream = copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            if (pointer_lease != nullptr) {
                drain_guard.track(pointer_lease);
            }
            drain_guard.track(
                std::make_shared<decltype(entries)>(entries));
            WaitForProducerEvent(cuda_stream, *producer_event);
            drain_guard.arm();
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = false;
            }
            worker_detail::LaunchUvaPageCopyKernel(
                src_host, dst_host, 0, static_cast<int>(capacity), cuda_stream,
                copy_sizes);
            SynchronizeWithEvent(cuda_stream, *done_event, drain_guard);
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = true;
            }
        });
    }

   public:
    // ================================================================
    // Direct host→CPU read/write for migration (no GPU staging)
    // ================================================================

    /**
     * Read all KV pages for a sequence directly to CPU tensors.
     * Returns (k_tensor, v_tensor). For MLA mode, v_tensor is empty (0-dim).
     * Shape: [num_layers, num_pages, page_size_tokens, num_heads, head_dim]
     *
     * Pages are copied VERBATIM, so a page-split region comes back as a uint8
     * byte carrier of exactly KPageBytes() per page: the trailing dimensions
     * are bytes, not token-major values, and the scale region lives in the
     * tail of each page. Reinterpret it with the layout, never as K values.
     */
    std::pair<torch::Tensor, torch::Tensor> ReadSequenceKVToCPU(
        std::int64_t sequence_id) const {
        const auto pages = page_table_.Pages(sequence_id);
        const std::size_t num_pages = pages.size();
        const std::size_t num_layers = config_.num_layers;
        const std::size_t page_tokens = config_.page_size_tokens;
        const std::size_t k_heads = config_.num_k_heads;
        const std::size_t k_dim = config_.k_head_dim;
        const std::size_t k_elem = config_.k_element_size_bytes;
        const std::size_t k_page_bytes = layout_.KPageBytes();

        // Determine torch dtype from element size. One byte per element means
        // a byte carrier (FP8 / page-split): hand it back as uint8 so no
        // consumer reads a scale byte as a K value.
        auto k_dtype = (k_elem == 1)   ? torch::kUInt8
                       : (k_elem == 2) ? torch::kBFloat16
                                       : torch::kFloat32;

        auto k_out = torch::empty(
            {(int64_t)num_layers, (int64_t)num_pages, (int64_t)page_tokens,
             (int64_t)k_heads, (int64_t)k_dim},
            torch::TensorOptions().dtype(k_dtype).device(torch::kCPU));

        auto* k_ptr = static_cast<std::byte*>(k_out.data_ptr());
        const std::byte* host_base = backend_.DataBase();

        for (std::size_t layer = 0; layer < num_layers; ++layer) {
            for (std::size_t p = 0; p < num_pages; ++p) {
                const void* src =
                    layout_.KPageAddress(host_base, layer, pages[p]);
                void* dst = k_ptr + (layer * num_pages + p) * k_page_bytes;
                std::memcpy(dst, src, k_page_bytes);
            }
        }

        // V cache (MHA only)
        torch::Tensor v_out;
        if constexpr (kHasVCache) {
            const std::size_t v_heads = config_.num_v_heads;
            const std::size_t v_dim = config_.v_head_dim;
            const std::size_t v_elem = config_.v_element_size_bytes;
            const std::size_t v_page_bytes = layout_.VPageBytes();
            auto v_dtype = (v_elem == 1)   ? torch::kUInt8
                           : (v_elem == 2) ? torch::kBFloat16
                                           : torch::kFloat32;

            v_out = torch::empty(
                {(int64_t)num_layers, (int64_t)num_pages,
                 (int64_t)page_tokens, (int64_t)v_heads, (int64_t)v_dim},
                torch::TensorOptions().dtype(v_dtype).device(torch::kCPU));

            auto* v_ptr = static_cast<std::byte*>(v_out.data_ptr());
            for (std::size_t layer = 0; layer < num_layers; ++layer) {
                for (std::size_t p = 0; p < num_pages; ++p) {
                    const void* src =
                        layout_.VPageAddress(host_base, layer, pages[p]);
                    void* dst =
                        v_ptr + (layer * num_pages + p) * v_page_bytes;
                    std::memcpy(dst, src, v_page_bytes);
                }
            }
        } else {
            v_out = torch::empty({0}, torch::kBFloat16);
        }

        logger_->info(
            "ReadSequenceKVToCPU: seq={}, pages={}, layers={}, k_page_bytes={}",
            sequence_id, num_pages, num_layers, k_page_bytes);

        return {std::move(k_out), std::move(v_out)};
    }

    /**
     * Read K pages for a sequence verbatim into a caller-supplied 1D
     * contiguous CPU uint8 buffer (no allocation).
     *
     * Copies up to min(num_layers * num_pages * k_page_bytes,
     * dst_bytes.numel()) bytes in the same (layer, page) order as
     * ReadSequenceKVToCPU, truncating cleanly on a partial trailing page when
     * dst_bytes ends mid-page. Returns exact bytes written.
     */
    std::size_t ReadSequenceKVIntoBuffer(std::int64_t sequence_id,
                                         torch::Tensor& dst_bytes) const {
        TORCH_CHECK(
            dst_bytes.device().is_cpu() &&
                dst_bytes.scalar_type() == torch::kUInt8 &&
                dst_bytes.dim() == 1 && dst_bytes.is_contiguous(),
            "ReadSequenceKVIntoBuffer requires a 1D contiguous CPU uint8 "
            "tensor");
        const auto pages = page_table_.Pages(sequence_id);
        const std::size_t num_pages = pages.size();
        const std::size_t num_layers = config_.num_layers;
        const std::size_t k_page_bytes = layout_.KPageBytes();
        const std::size_t total_available =
            num_layers * num_pages * k_page_bytes;
        const std::size_t capacity =
            static_cast<std::size_t>(dst_bytes.numel());
        const std::size_t to_copy = std::min(total_available, capacity);
        if (to_copy == 0) {
            logger_->debug(
                "ReadSequenceKVIntoBuffer: seq={}, pages={}, layers={}, "
                "k_page_bytes={}, written=0",
                sequence_id, num_pages, num_layers, k_page_bytes);
            return 0;
        }

        auto* dst_ptr = static_cast<std::byte*>(dst_bytes.data_ptr());
        const std::byte* host_base = backend_.DataBase();
        std::size_t remaining = to_copy;
        std::size_t offset = 0;

        for (std::size_t layer = 0; layer < num_layers && remaining > 0;
             ++layer) {
            for (std::size_t p = 0; p < num_pages && remaining > 0; ++p) {
                const void* src =
                    layout_.KPageAddress(host_base, layer, pages[p]);
                const std::size_t take = std::min(k_page_bytes, remaining);
                std::memcpy(dst_ptr + offset, src, take);
                offset += take;
                remaining -= take;
            }
        }

        logger_->debug(
            "ReadSequenceKVIntoBuffer: seq={}, pages={}, layers={}, "
            "k_page_bytes={}, written={}",
            sequence_id, num_pages, num_layers, k_page_bytes, offset);
        return offset;
    }

    /**
     * Write KV data from CPU tensors directly to host pages.
     * For MLA mode, v_tensor is ignored.
     * k_tensor shape: [num_layers, num_pages, page_size_tokens, num_k_heads, k_head_dim]
     */
    void WriteSequenceKVFromCPU(std::int64_t sequence_id,
                                const torch::Tensor& k_tensor,
                                const std::optional<torch::Tensor>& v_tensor = std::nullopt) {
        const auto pages = page_table_.Pages(sequence_id);
        const std::size_t num_pages = pages.size();
        const std::size_t num_layers = config_.num_layers;
        const std::size_t k_page_bytes = layout_.KPageBytes();

        if ((std::size_t)k_tensor.size(0) != num_layers ||
            (std::size_t)k_tensor.size(1) != num_pages) {
            throw std::invalid_argument(
                "WriteSequenceKVFromCPU: k_tensor shape mismatch "
                "(expected layers=" +
                std::to_string(num_layers) +
                " pages=" + std::to_string(num_pages) + ")");
        }
        // Pages are written VERBATIM, so the source must carry exactly one
        // page of BYTES per (layer, page). A tensor of the right shape but
        // the wrong element size would otherwise write a page's worth of
        // bytes out of a smaller buffer, or silently truncate a page-split
        // page's scale region.
        {
            const std::size_t provided_bytes =
                static_cast<std::size_t>(k_tensor.numel()) *
                static_cast<std::size_t>(k_tensor.element_size());
            const std::size_t required_bytes =
                num_layers * num_pages * k_page_bytes;
            if (provided_bytes != required_bytes) {
                throw std::invalid_argument(
                    "WriteSequenceKVFromCPU: k_tensor holds " +
                    std::to_string(provided_bytes) + " bytes but " +
                    std::to_string(required_bytes) +
                    " bytes of host pages are being written");
            }
        }

        const auto* k_ptr =
            static_cast<const std::byte*>(k_tensor.data_ptr());
        std::byte* host_base = backend_.DataBase();

        for (std::size_t layer = 0; layer < num_layers; ++layer) {
            for (std::size_t p = 0; p < num_pages; ++p) {
                void* dst =
                    layout_.KPageAddress(host_base, layer, pages[p]);
                const void* src =
                    k_ptr + (layer * num_pages + p) * k_page_bytes;
                std::memcpy(dst, src, k_page_bytes);
            }
        }

        if constexpr (kHasVCache) {
            if (v_tensor.has_value() && v_tensor->numel() > 0) {
                const std::size_t v_page_bytes = layout_.VPageBytes();
                const auto* v_ptr =
                    static_cast<const std::byte*>(v_tensor->data_ptr());
                for (std::size_t layer = 0; layer < num_layers; ++layer) {
                    for (std::size_t p = 0; p < num_pages; ++p) {
                        void* dst = layout_.VPageAddress(host_base, layer,
                                                        pages[p]);
                        const void* src =
                            v_ptr + (layer * num_pages + p) * v_page_bytes;
                        std::memcpy(dst, src, v_page_bytes);
                    }
                }
            }
        }

        logger_->info(
            "WriteSequenceKVFromCPU: seq={}, pages={}, layers={}",
            sequence_id, num_pages, num_layers);
    }

   private:
    struct PageLocation {
        std::int32_t page_idx = -1;
        std::size_t page_offset_tokens = 0;
    };

    struct DevicePointerBatch {
        torch::Tensor sequence_ids;
        torch::Tensor k_device_ptrs;
        std::optional<torch::Tensor> v_device_ptrs;
    };

    struct PageCopyPlan {
        std::vector<uint8_t*> host_sources;
        std::vector<uint8_t*> device_dests;
        std::size_t entries_per_layer = 0;
    };

    // The UVA page-copy kernel reads its src/dst pointer arrays straight from
    // pinned host memory. Task lambdas run on the background worker thread,
    // where a cudaMalloc/cudaFree or a pageable H2D copy serializes with the
    // compute stream: with an NCCL collective in flight there, decode ranks
    // hang. So pinned pointer slots are leased from a persistent pool on the
    // calling thread and returned only after SynchronizeWithEvent completes.
    // Layout: `regions` blocks of [src (capacity) | dst (capacity)].
    std::shared_ptr<worker_detail::PinnedPointerSlotLease>
    AcquirePinnedPointerSlots(std::size_t regions,
                              std::size_t capacity) const {
        const std::size_t required = 2 * regions * capacity;
        if (pointer_slot_pool_ != nullptr) {
            return std::make_shared<worker_detail::PinnedPointerSlotLease>(
                pointer_slot_pool_, pointer_slot_pool_->Acquire(required));
        }
        auto slot =
            std::make_unique<worker_detail::PinnedPointerSlotPool::Slot>(
                device_index_);
        slot->EnsureCapacity(required);
        return std::make_shared<worker_detail::PinnedPointerSlotLease>(
            nullptr, std::move(slot));
    }

    static void LaunchPlanFromPinned(const PageCopyPlan& plan,
                                     torch::Tensor& slots, std::size_t region,
                                     std::size_t capacity,
                                     std::size_t page_bytes,
                                     cudaStream_t stream) {
        const std::size_t n = plan.host_sources.size();
        if (n == 0 || page_bytes == 0) {
            return;
        }
        if (n > capacity || 2 * (region + 1) * capacity >
                                static_cast<std::size_t>(slots.numel())) {
            throw std::logic_error(
                "page copy plan exceeds its pinned pointer slots");
        }
        auto** src = reinterpret_cast<uint8_t**>(
                         slots.data_ptr<std::int64_t>()) +
                     2 * region * capacity;
        auto** dst = src + capacity;
        std::memcpy(src, plan.host_sources.data(), n * sizeof(uint8_t*));
        std::memcpy(dst, plan.device_dests.data(), n * sizeof(uint8_t*));
        worker_detail::LaunchUvaPageCopyKernel(
            src, dst, page_bytes, static_cast<int>(n), stream);
    }

    static void LaunchPlanToDevice(
        const PageCopyPlan& plan,
        const std::shared_ptr<worker_detail::PinnedPointerSlotLease>&
            pointer_lease,
        std::size_t region, std::size_t capacity, std::size_t page_bytes,
        cudaStream_t stream) {
        const std::size_t n = plan.host_sources.size();
        if (n == 0 || page_bytes == 0) {
            return;
        }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        // Use the Copy Engine (0 SMs) via cudaMemcpy3DBatchAsync
        // with per-layer contiguous run coalescing so host-to-device page
        // loads never starve compute kernels or CUDA graphs. Never coalesce
        // across layer boundaries so each op stays inside one cudaHostRegister
        // segment.
        const std::size_t layer_span =
            plan.entries_per_layer > 0 ? plan.entries_per_layer : n;
        if (stream != nullptr) {
            constexpr std::size_t kMaxBatchOps = 65536;
            std::vector<cudaMemcpy3DBatchOp> ops;
            ops.reserve(std::min(n, kMaxBatchOps));
            std::size_t idx = 0;
            bool fallback_to_async_loop = false;
            bool submitted_any = false;
            while (idx < n) {
                ops.clear();
                while (idx < n && ops.size() < kMaxBatchOps) {
                    uint8_t* run_src = plan.host_sources[idx];
                    uint8_t* run_dst = plan.device_dests[idx];
                    std::size_t run_bytes = page_bytes;
                    const std::size_t layer_end =
                        ((idx / layer_span) + 1) * layer_span;
                    ++idx;
                    while (idx < n && idx < layer_end &&
                           plan.host_sources[idx] == run_src + run_bytes &&
                           plan.device_dests[idx] == run_dst + run_bytes) {
                        run_bytes += page_bytes;
                        ++idx;
                    }
                    cudaMemcpy3DBatchOp op{};
                    op.src.type = cudaMemcpyOperandTypePointer;
                    op.src.op.ptr.ptr = static_cast<void*>(run_src);
                    op.src.op.ptr.rowLength = run_bytes;
                    op.src.op.ptr.layerHeight = 1;
                    op.dst.type = cudaMemcpyOperandTypePointer;
                    op.dst.op.ptr.ptr = static_cast<void*>(run_dst);
                    op.dst.op.ptr.rowLength = run_bytes;
                    op.dst.op.ptr.layerHeight = 1;
                    op.extent = make_cudaExtent(run_bytes, 1, 1);
                    op.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                    op.flags = 0;
                    ops.push_back(op);
                }
#if CUDART_VERSION >= 13000
                const cudaError_t err = cudaMemcpy3DBatchAsync(
                    ops.size(), ops.data(), 0ULL, stream);
#else
                std::size_t fail_idx = 0;
                const cudaError_t err = cudaMemcpy3DBatchAsync(
                    ops.size(), ops.data(), &fail_idx, 0ULL, stream);
#endif
                if (err == cudaErrorNotSupported && !submitted_any) {
                    (void)cudaGetLastError();
                    fallback_to_async_loop = true;
                    break;
                }
                CUDA_CHECK(err);
                submitted_any = true;
            }
            if (!fallback_to_async_loop) {
                return;
            }
        }
        std::size_t idx = 0;
        while (idx < n) {
            uint8_t* run_src = plan.host_sources[idx];
            uint8_t* run_dst = plan.device_dests[idx];
            std::size_t run_bytes = page_bytes;
            const std::size_t layer_end =
                ((idx / layer_span) + 1) * layer_span;
            ++idx;
            while (idx < n && idx < layer_end &&
                   plan.host_sources[idx] == run_src + run_bytes &&
                   plan.device_dests[idx] == run_dst + run_bytes) {
                run_bytes += page_bytes;
                ++idx;
            }
            CUDA_CHECK(cudaMemcpyAsync(static_cast<void*>(run_dst),
                                       static_cast<const void*>(run_src),
                                       run_bytes, cudaMemcpyHostToDevice,
                                       stream));
        }
        (void)pointer_lease;
        (void)region;
        (void)capacity;
#else
        LaunchPlanFromPinned(plan, pointer_lease->slot->tensor, region,
                             capacity, page_bytes, stream);
#endif
    }

    struct CopyPointerPair {
        std::uintptr_t host = 0;
        std::uintptr_t device = 0;

        bool operator==(const CopyPointerPair& other) const {
            return host == other.host && device == other.device;
        }
    };

    struct CopyPointerPairHash {
        std::size_t operator()(const CopyPointerPair& pair) const {
            return static_cast<std::size_t>(
                HashCombine(pair.host, pair.device));
        }
    };

    static inline constexpr std::string_view kClassTag =
        "HostPagedKVWorkerView";

    KVAsyncTask AsyncOffloadLayerKVRangeToHostImpl(
        std::size_t layer_idx, std::vector<std::int64_t> sequence_ids,
        torch::Tensor k_tensor, std::optional<torch::Tensor> v_tensor,
        SequenceLengths raw_start_positions, SequenceLengths token_counts,
        std::string_view op_name,
        std::optional<torch::Tensor> scale_tensor = std::nullopt) {
        EnsureNotShutDown("AsyncOffloadLayerKVRangeToHostImpl");
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, op_name);
        EnsureDeviceReady();
        const std::size_t batch = sequence_ids.size();
        if (batch == 0) {
            return LaunchAsyncTask([] {});
        }
        const std::size_t tokens_per_sequence =
            ValidateKTensorShape(k_tensor, batch);
        ValidateSequenceLengthsInput(raw_start_positions, batch, op_name);
        ValidateSequenceLengthsInput(token_counts, batch, op_name);
        auto prepared_scales = PrepareScaleTensor(
            std::move(scale_tensor), batch * tokens_per_sequence, op_name);
        torch::Tensor prepared_k = std::move(k_tensor);
        std::optional<torch::Tensor> prepared_v;
        if (v_tensor.has_value()) {
            if constexpr (kHasVCache) {
                ValidateVTensorShape(*v_tensor, batch, tokens_per_sequence);
                prepared_v = std::move(*v_tensor);
            } else {
                throw std::invalid_argument(
                    "V tensor provided but V cache is disabled");
            }
        }
        auto producer_event = RecordProducerEvent();
        std::string op_name_string(op_name);

        std::vector<std::vector<std::int32_t>> per_seq_pages(sequence_ids.size());
        for (std::size_t i = 0; i < sequence_ids.size(); ++i) {
            per_seq_pages[i] = page_table_.Pages(sequence_ids[i]);
        }

        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kDeviceToHost),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_, layout = layout_, geometry = geometry_,
            host_base = backend_.DataBase(), physical_layer_idx,
            sequence_ids = std::move(sequence_ids),
            per_seq_pages = std::move(per_seq_pages),
            raw_start_positions = std::move(raw_start_positions),
            token_counts = std::move(token_counts), prepared_k, prepared_v,
            prepared_scales, tokens_per_sequence, producer_event,
            op_name = std::move(op_name_string)]() {
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            worker_detail::ScopedCudaEvent done_event(logger);
            const auto cuda_stream =
                copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            drain_guard.track(
                std::make_shared<decltype(prepared_k)>(prepared_k));
            drain_guard.track(
                std::make_shared<decltype(prepared_v)>(prepared_v));
            drain_guard.track(
                std::make_shared<decltype(prepared_scales)>(prepared_scales));
            WaitForProducerEvent(cuda_stream, *producer_event);

            const auto* k_base =
                static_cast<const std::byte*>(prepared_k.data_ptr());
            const std::size_t k_token_bytes = geometry.KDataTokenBytes();
            const std::size_t k_seq_stride =
                tokens_per_sequence * k_token_bytes;
            const std::size_t scale_token_bytes =
                geometry.ScaleTokenBytes();
            const std::byte* scale_base =
                prepared_scales.has_value()
                    ? static_cast<const std::byte*>(
                          prepared_scales->data_ptr())
                    : nullptr;
            const std::size_t scale_seq_stride =
                tokens_per_sequence * scale_token_bytes;

            const std::byte* v_base = nullptr;
            std::size_t v_token_bytes = 0;
            std::size_t v_seq_stride = 0;
            if (prepared_v.has_value()) {
                if constexpr (kHasVCache) {
                    v_base = static_cast<const std::byte*>(
                        prepared_v->data_ptr());
                    v_token_bytes =
                        geometry.template VTokenBytes<kHasVCache>();
                    v_seq_stride =
                        tokens_per_sequence * v_token_bytes;
                }
            }

            for (std::size_t batch_idx = 0;
                 batch_idx < sequence_ids.size(); ++batch_idx) {
                const std::int64_t sequence_id = sequence_ids[batch_idx];
                const auto& pages = per_seq_pages[batch_idx];
                const std::size_t raw_start = ResolveSequenceLength(
                    raw_start_positions, batch_idx, sequence_id,
                    std::nullopt, op_name);
                const std::size_t tokens_to_copy = ResolveSequenceLength(
                    token_counts, batch_idx, sequence_id,
                    tokens_per_sequence, op_name);
                if (tokens_to_copy == 0) {
                    continue;
                }
                if (raw_start >
                    std::numeric_limits<std::size_t>::max() -
                        tokens_to_copy) {
                    throw std::out_of_range(
                        op_name + ": raw range overflows size_t");
                }
                geometry.ValidatePageCapacity(
                    pages, raw_start + tokens_to_copy, op_name);

                const auto* seq_k_src =
                    k_base + batch_idx * k_seq_stride;
                const std::byte* seq_scale_src =
                    scale_base == nullptr
                        ? nullptr
                        : scale_base + batch_idx * scale_seq_stride;
                ForEachPageChunk(geometry.PageSizeTokens(),
                    pages, raw_start, tokens_to_copy,
                    [&](std::int32_t page_idx,
                        std::size_t page_offset_tokens,
                        std::size_t chunk_tokens,
                        std::size_t relative_token_offset) {
                        std::byte* dst = layout.KDataTokenAddress(
                            host_base, physical_layer_idx, page_idx,
                            page_offset_tokens);
                        const std::byte* src =
                            seq_k_src +
                            relative_token_offset * k_token_bytes;
                        drain_guard.arm();
                        EnqueueCopy(
                            src, dst, chunk_tokens * k_token_bytes,
                            CopyDirection::kDeviceToHost, cuda_stream);
                        if (seq_scale_src != nullptr) {
                            std::byte* scale_dst =
                                layout.ScaleTokenAddress(
                                    host_base, physical_layer_idx,
                                    page_idx, page_offset_tokens);
                            const std::byte* scale_src =
                                seq_scale_src +
                                relative_token_offset * scale_token_bytes;
                            EnqueueCopy(
                                scale_src, scale_dst,
                                chunk_tokens * scale_token_bytes,
                                CopyDirection::kDeviceToHost, cuda_stream);
                        }
                    });
                if constexpr (kHasVCache) {
                    if (v_base != nullptr) {
                        const auto* seq_v_src =
                            v_base + batch_idx * v_seq_stride;
                        ForEachPageChunk(geometry.PageSizeTokens(),
                            pages, raw_start, tokens_to_copy,
                            [&](std::int32_t page_idx,
                                std::size_t page_offset_tokens,
                                std::size_t chunk_tokens,
                                std::size_t relative_token_offset) {
                                std::byte* dst =
                                    layout.template VPageAddress<>(
                                        host_base, physical_layer_idx,
                                        page_idx) +
                                    page_offset_tokens * v_token_bytes;
                                const std::byte* src =
                                    seq_v_src +
                                    relative_token_offset * v_token_bytes;
                                EnqueueCopy(
                                    src, dst,
                                    chunk_tokens * v_token_bytes,
                                    CopyDirection::kDeviceToHost,
                                    cuda_stream);
                            });
                    }
                }
            }
            SynchronizeWithEvent(cuda_stream, done_event, drain_guard);
        });
    }

    void* KPhysicalPagePtr(std::size_t physical_layer_idx,
                           std::int32_t page_idx) {
        geometry_.EnsureLayerBounds(physical_layer_idx, kClassTag);
        geometry_.EnsurePageBounds(page_idx, kClassTag);
        return static_cast<void*>(layout_.KPageAddress(
            backend_.DataBase(), physical_layer_idx, page_idx));
    }

    const void* KPhysicalPagePtr(std::size_t physical_layer_idx,
                                 std::int32_t page_idx) const {
        geometry_.EnsureLayerBounds(physical_layer_idx, kClassTag);
        geometry_.EnsurePageBounds(page_idx, kClassTag);
        return static_cast<const void*>(layout_.KPageAddress(
            backend_.DataBase(), physical_layer_idx, page_idx));
    }

    template <bool Enabled = Layout::kHasVCache,
              typename = std::enable_if_t<Enabled>>
    void* VPhysicalPagePtr(std::size_t physical_layer_idx,
                           std::int32_t page_idx) {
        geometry_.EnsureLayerBounds(physical_layer_idx, kClassTag);
        geometry_.EnsurePageBounds(page_idx, kClassTag);
        return static_cast<void*>(layout_.template VPageAddress<>(
            backend_.DataBase(), physical_layer_idx, page_idx));
    }

    template <bool Enabled = Layout::kHasVCache,
              typename = std::enable_if_t<Enabled>>
    const void* VPhysicalPagePtr(std::size_t physical_layer_idx,
                                 std::int32_t page_idx) const {
        geometry_.EnsureLayerBounds(physical_layer_idx, kClassTag);
        geometry_.EnsurePageBounds(page_idx, kClassTag);
        return static_cast<const void*>(layout_.template VPageAddress<>(
            backend_.DataBase(), physical_layer_idx, page_idx));
    }

    void RegisterPinnedMemory() {
        if (pinned_registered_) {
            return;
        }
        if (device_index_ < 0) {
            throw std::runtime_error(
                "device_index must be set before registering pinned memory");
        }
        std::byte* base = backend_.DataBase();
        const std::size_t bytes = layout_.DataSectionBytes();
        if (base == nullptr || bytes == 0) {
            return;
        }
        // One cudaHostRegister above the driver's per-call ceiling fails
        // with out-of-memory. Register in segments planned
        // by the same planner the weight store uses; every page copy stays
        // inside one layer, so per-layer extents keep each copy inside one
        // registration.
        std::vector<std::pair<int64_t, int64_t>> extents;
        extents.reserve(config_.num_layers);
        for (std::size_t layer = 0; layer < config_.num_layers; ++layer) {
            const int64_t begin = static_cast<int64_t>(
                layout_.KPageAddress(base, layer, 0) - base);
            const int64_t end =
                layer + 1 < config_.num_layers
                    ? static_cast<int64_t>(
                          layout_.KPageAddress(base, layer + 1, 0) - base)
                    : static_cast<int64_t>(bytes);
            extents.emplace_back(begin, end);
        }
        const auto segments = ::plan_host_registration_segments(
            std::move(extents), static_cast<int64_t>(bytes),
            ::kMaxHostRegistrationBytes,
            static_cast<int64_t>(sysconf(_SC_PAGESIZE)));
        auto mapping = std::make_shared<worker_detail::PinnedHostMapping>(
            backend_owner_, device_index_, logger_);
        mapping->segments.reserve(segments.size());
        // The lease unregisters any segments registered before an error.
        for (const auto& [seg_begin, seg_end] : segments) {
            void* seg_base = static_cast<void*>(base + seg_begin);
            worker_detail::RegisterPinnedRange(
                seg_base, static_cast<std::size_t>(seg_end - seg_begin),
                device_index_, logger_);
            mapping->segments.push_back(seg_base);
        }
        logger_->info(
            "Host KV registered {:.3f} GiB with CUDA in {} segment(s) of at "
            "most {} GiB",
            static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
            segments.size(), ::kMaxHostRegistrationBytes >> 30);
        pinned_mapping_ = std::move(mapping);
        pinned_registered_ = true;
        pinned_base_ = static_cast<void*>(base);
        pinned_bytes_ = bytes;
    }

    void UnregisterPinnedMemory() {
        if (!pinned_registered_) {
            return;
        }
        if (pinned_mapping_ && pinned_mapping_.use_count() == 1) {
            // Preserve explicit shutdown errors when no task owns this lease.
            pinned_mapping_->Unregister();
        }
        pinned_mapping_.reset();
        pinned_registered_ = false;
        pinned_base_ = nullptr;
        pinned_bytes_ = 0;
    }

    enum class CopyDirection { kHostToDevice, kDeviceToHost };

    void InitializeCopyStreams() {
        if (copy_streams_ready_) {
            return;
        }
        if (device_index_ < 0) {
            throw std::runtime_error(
                "device_index must be set before initializing copy streams");
        }
        c10::cuda::OptionalCUDAGuard guard(device_index_);
        h2d_stream_.emplace(at::cuda::getStreamFromPool(
            /* isHighPriority */ false, device_index_));
        d2h_stream_.emplace(at::cuda::getStreamFromPool(
            /* isHighPriority */ false,
            device_index_));  // the flag is NonBlocking Stream
        decode_staging_pool_ =
            std::make_shared<worker_detail::DecodeDmaStagingPool>(
                device_index_);
        pointer_slot_pool_ =
            std::make_shared<worker_detail::PinnedPointerSlotPool>(
                device_index_);
        event_pool_ = std::make_shared<worker_detail::CudaEventPool>(
            device_index_, logger_);
        copy_streams_ready_ = true;
        logger_->info("Initialized dedicated copy streams on device {}",
                      device_index_);
    }

    void ResetCopyStreams() noexcept {
        copy_streams_ready_ = false;
        if (event_pool_ != nullptr) {
            event_pool_->Clear();
            event_pool_.reset();
        }
        if (decode_staging_pool_ != nullptr) {
            decode_staging_pool_->Clear();
            decode_staging_pool_.reset();
        }
        if (pointer_slot_pool_ != nullptr) {
            pointer_slot_pool_->Clear();
            pointer_slot_pool_.reset();
        }
        h2d_stream_.reset();
        d2h_stream_.reset();
    }

    at::cuda::CUDAStream CopyStreamHandle(CopyDirection direction) const {
        const auto& stream = direction == CopyDirection::kHostToDevice
                                 ? h2d_stream_ : d2h_stream_;
        if (!copy_streams_ready_ || !stream.has_value()) {
            throw std::runtime_error(
                "Copy streams are not initialized; call Initialize first");
        }
        return *stream;
    }

    static constexpr cudaMemcpyKind ToCudaMemcpyKind(CopyDirection direction) {
        return direction == CopyDirection::kHostToDevice
                   ? cudaMemcpyHostToDevice
                   : cudaMemcpyDeviceToHost;
    }

    static void EnqueueCopy(const std::byte* src, std::byte* dst,
                            std::size_t num_bytes, CopyDirection direction,
                            cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<void*>(dst),
                                   static_cast<const void*>(src), num_bytes,
                                   ToCudaMemcpyKind(direction), stream));
    }

    void EnsureNotShutDown(std::string_view op_name) const {
        if (shutdown_) {
            throw std::runtime_error(std::string(op_name) +
                                     ": HostPagedKVWorkerView is shut down");
        }
    }

    void EnsureDeviceReady() const {
        if (device_index_ < 0) {
            throw std::runtime_error(
                "HostPagedKVWorkerView must be initialized before async "
                "operations");
        }
        if (!copy_streams_ready_) {
            throw std::runtime_error(
                "Copy streams are not initialized; call Initialize first");
        }
    }

    void ValidateCudaTensor(const torch::Tensor& tensor) const {
        if (!tensor.is_cuda()) {
            throw std::invalid_argument("Tensor must reside on CUDA device");
        }
        if (tensor.device().index() != device_index_) {
            throw std::invalid_argument(
                "Tensor device index does not match worker view device");
        }
    }

    void EnsureContiguousTensor(const torch::Tensor& tensor,
                                std::string_view tensor_name) const {
        if (!tensor.is_contiguous()) {
            throw std::invalid_argument(std::string(tensor_name) +
                                        " must be contiguous");
        }
    }

    void EnsureSequenceRegistered(std::int64_t sequence_id) const {
        if (page_table_.Contains(sequence_id)) {
            return;
        }
        std::ostringstream oss;
        oss << "Sequence " << sequence_id
            << " is not registered. Call RegisterSequences before allocating "
               "or growing pages.";
        throw std::logic_error(oss.str());
    }

    void EnsureSequencesRegistered(
        const std::vector<std::int64_t>& sequence_ids) const {
        for (std::int64_t sequence_id : sequence_ids) {
            EnsureSequenceRegistered(sequence_id);
        }
    }

    void AppendAllocatedPages(std::int64_t sequence_id,
                              const std::vector<std::int32_t>& pages) {
        if (pages.empty()) {
            return;
        }
        if (page_table_.Contains(sequence_id)) {
            page_table_.AppendPages(sequence_id, pages);
        } else {
            page_table_.RegisterOrUpdate(sequence_id, pages);
        }
    }

    void ValidateSequenceLengthsInput(const SequenceLengths& sequence_lengths,
                                      std::size_t expected_batch,
                                      std::string_view op_name) const {
        std::visit(
            [&](const auto& container) {
                using Container = std::decay_t<decltype(container)>;
                if constexpr (std::is_same_v<Container, SequenceLengthVector>) {
                    if (container.size() != expected_batch) {
                        std::ostringstream oss;
                        oss << op_name << ": sequence_lengths vector size ("
                            << container.size()
                            << ") must match sequence_ids size ("
                            << expected_batch << ")";
                        throw std::invalid_argument(oss.str());
                    }
                }
            },
            sequence_lengths);
    }

    void LogFirstTokenPerPage(std::size_t layer_idx,
                              const std::vector<std::int64_t>& sequence_ids,
                              const SequenceLengths& sequence_lengths,
                              std::size_t tokens_per_sequence,
                              std::byte* host_base) const {
        constexpr std::string_view kOpName = "AsyncOffloadLayerKVToHost";
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, kOpName);
        const std::size_t tokens_per_page = geometry_.PageSizeTokens();
        if (host_base == nullptr) {
            logger_->warn(
                "LogFirstTokenPerPage: host base is null, skipping logging");
            return;
        }
        for (std::size_t batch_idx = 0; batch_idx < sequence_ids.size();
             ++batch_idx) {
            const std::int64_t sequence_id = sequence_ids[batch_idx];
            const std::size_t tokens_to_copy =
                ResolveSequenceLength(sequence_lengths, batch_idx, sequence_id,
                                      tokens_per_sequence, kOpName);
            if (tokens_to_copy == 0) {
                continue;
            }
            const auto pages = page_table_.Pages(sequence_id);
            for (std::size_t slot = 0; slot < pages.size(); ++slot) {
                if (!PageContainsTokens(slot, tokens_to_copy,
                                        tokens_per_page)) {
                    break;
                }
                const std::int32_t page_idx = pages[slot];
                const std::byte* token_ptr =
                    layout_.KPageAddress(host_base, physical_layer_idx,
                                         page_idx);
                logger_->info(
                    "Layer {} Seq {} Page {} first_token_hex {}", layer_idx,
                    sequence_id, page_idx,
                    geometry_.DescribeBytes(token_ptr,
                                            geometry_.KDataTokenBytes()));
            }
        }
    }

    void LogDecodeNeighborhood(std::size_t layer_idx,
                               const std::vector<std::int64_t>& sequence_ids,
                               const SequenceLengths& sequence_lengths,
                               std::byte* host_base,
                               std::size_t neighborhood = 1) const {
        const std::size_t physical_layer_idx =
            ResolvePhysicalLayer(layer_idx, "LogDecodeNeighborhood");
        if (host_base == nullptr) {
            logger_->warn("LogDecodeNeighborhood: host_base is null, skipping");
            return;
        }

        const std::size_t k_token_bytes = geometry_.KDataTokenBytes();

        for (std::size_t batch_idx = 0; batch_idx < sequence_ids.size();
             ++batch_idx) {
            const std::int64_t sequence_id = sequence_ids[batch_idx];
            const std::size_t start_token =
                ResolveSequenceLength(sequence_lengths, batch_idx, sequence_id,
                                      std::nullopt, "LogDecodeNeighborhood");

            const auto pages = page_table_.Pages(sequence_id);

            const std::size_t begin =
                (start_token > neighborhood) ? start_token - neighborhood : 0;
            const std::size_t end = start_token + neighborhood;

            for (std::size_t token_idx = begin; token_idx <= end; ++token_idx) {
                try {
                    geometry_.ValidatePageCapacity(pages, token_idx + 1,
                                                   "LogDecodeNeighborhood");
                } catch (const std::exception& ex) {
                    logger_->warn(
                        "LogDecodeNeighborhood: layer={} seq={} token_idx={} "
                        "exceeds capacity: {}",
                        layer_idx, sequence_id, token_idx, ex.what());
                    continue;
                }

                const auto location = ResolvePageLocation(
                    geometry_.PageSizeTokens(), pages, sequence_id, token_idx,
                    "LogDecodeNeighborhood");

                const std::byte* token_ptr = layout_.KDataTokenAddress(
                    host_base, physical_layer_idx, location.page_idx,
                    location.page_offset_tokens);

                logger_->info(
                    "DecodeDebug layer={} seq={} token_idx={} "
                    "(page_idx={}, page_offset={}) first_token_bytes={}",
                    layer_idx, sequence_id, token_idx, location.page_idx,
                    location.page_offset_tokens,
                    geometry_.DescribeBytes(token_ptr, k_token_bytes));
            }
        }
    }

    void LogPageBytes(const char* tag, std::size_t layer_idx,
                      std::int64_t sequence_id, std::int32_t page_idx,
                      const void* ptr, std::size_t token_bytes) const {
        if (logger_ == nullptr || ptr == nullptr || token_bytes == 0) {
            return;
        }
        const auto bytes = geometry_.DescribeBytes(
            static_cast<const std::byte*>(ptr), token_bytes);
        logger_->info(
            "GetSequenceLayerPagePointers {} layer={} seq={} page={} "
            "first_bytes={}",
            tag, layer_idx, sequence_id, page_idx, bytes);
    }

    bool PageContainsTokens(std::size_t page_slot, std::size_t tokens_available,
                            std::size_t tokens_per_page) const {
        const std::size_t page_start_token = page_slot * tokens_per_page;
        return tokens_available > page_start_token;
    }

    static PageLocation ResolvePageLocation(
        std::size_t tokens_per_page, const std::vector<std::int32_t>& pages,
        std::int64_t sequence_id, std::size_t token_index,
        std::string_view op_name) {
        if (pages.empty()) {
            std::ostringstream oss;
            oss << op_name << ": sequence " << sequence_id
                << " has no allocated pages";
            throw std::out_of_range(oss.str());
        }
        const std::size_t page_slot = token_index / tokens_per_page;
        if (page_slot >= pages.size()) {
            std::ostringstream oss;
            oss << op_name << ": sequence " << sequence_id << " token index "
                << token_index
                << " exceeds allocated capacity (pages=" << pages.size() << ")";
            throw std::out_of_range(oss.str());
        }
        PageLocation location;
        location.page_idx = pages[page_slot];
        location.page_offset_tokens = token_index % tokens_per_page;
        return location;
    }

    static std::size_t ResolveSequenceLength(
        const SequenceLengths& sequence_lengths, std::size_t batch_idx,
        std::int64_t sequence_id, std::optional<std::size_t> max_tokens,
        std::string_view op_name) {
        return std::visit(
            [&](const auto& container) -> std::size_t {
                using Container = std::decay_t<decltype(container)>;
                if constexpr (std::is_same_v<Container, SequenceLengthMap>) {
                    const auto it = RequireSequenceLengthIterator(
                        container, sequence_id, op_name);
                    const std::size_t length = it->second;
                    EnsureLengthWithinTensorCapacity(sequence_id, length,
                                                     max_tokens, op_name);
                    return length;
                } else {
                    EnsureSequenceLengthsVectorIndex(batch_idx,
                                                     container.size(), op_name);
                    const std::size_t length = container[batch_idx];
                    EnsureLengthWithinTensorCapacity(sequence_id, length,
                                                     max_tokens, op_name);
                    return length;
                }
            },
            sequence_lengths);
    }

    static void EnsureSequenceLengthsVectorIndex(
        std::size_t batch_idx, std::size_t size, std::string_view op_name) {
        if (batch_idx >= size) {
            std::ostringstream oss;
            oss << op_name
                << ": sequence_lengths vector is missing entry for batch index "
                << batch_idx << " (size=" << size << ")";
            throw std::out_of_range(oss.str());
        }
    }

    static void EnsureLengthWithinTensorCapacity(
        std::int64_t sequence_id, std::size_t length,
        std::optional<std::size_t> max_tokens, std::string_view op_name) {
        if (!max_tokens.has_value()) {
            return;
        }
        if (length > max_tokens.value()) {
            std::ostringstream oss;
            oss << op_name
                << ": sequence length exceeds tensor capacity for sequence "
                << sequence_id << " (length=" << length
                << ", capacity=" << max_tokens.value() << ")";
            throw std::out_of_range(oss.str());
        }
    }

    DevicePointerBatch PrepareDevicePointerBatch(
        torch::Tensor sequence_ids, torch::Tensor k_device_ptrs,
        std::optional<torch::Tensor> v_device_ptrs,
        std::string_view op_name) const {
        DevicePointerBatch batch;
        batch.sequence_ids = ValidateCpuTensor1D(
            std::move(sequence_ids), torch::kInt64, "sequence_ids", op_name);
        batch.k_device_ptrs = ValidatePointerMatrix(std::move(k_device_ptrs),
                                                    "k_device_ptrs", op_name);
        if (v_device_ptrs.has_value()) {
            if constexpr (!kHasVCache) {
                throw std::invalid_argument(
                    std::string(op_name) +
                    ": v_device_ptrs provided but V cache is disabled");
            }
            auto validated = ValidatePointerMatrix(std::move(*v_device_ptrs),
                                                   "v_device_ptrs", op_name);
            if (validated.sizes() != batch.k_device_ptrs.sizes()) {
                std::ostringstream oss;
                oss << op_name
                    << ": v_device_ptrs must match k_device_ptrs shape";
                throw std::invalid_argument(oss.str());
            }
            batch.v_device_ptrs = std::move(validated);
        }

        if (batch.k_device_ptrs.numel() > 0 &&
            batch.k_device_ptrs.le(0).any().template item<bool>()) {
            std::ostringstream oss;
            oss << op_name << ": k_device_ptrs must be non-zero";
            throw std::invalid_argument(oss.str());
        }
        if (batch.v_device_ptrs.has_value() &&
            batch.v_device_ptrs->numel() > 0 &&
            batch.v_device_ptrs->le(0).any().template item<bool>()) {
            std::ostringstream oss;
            oss << op_name << ": v_device_ptrs must be non-zero";
            throw std::invalid_argument(oss.str());
        }

        return batch;
    }

    template <typename HostPtrProvider>
    static PageCopyPlan BuildPageCopyPlan(
        const Layout& layout, std::byte* host_base,
        const HostPagedKVGeometry& geometry,
        const std::vector<std::vector<std::int32_t>>& page_table,
        const std::vector<std::size_t>& sequence_offsets,
        std::size_t num_layers, std::size_t row_stride,
        std::size_t total_entries, const std::int64_t* device_ptr_matrix,
        HostPtrProvider&& host_ptr_provider, std::string_view op_name,
        const std::vector<std::size_t>* host_page_offsets = nullptr) {
        if (device_ptr_matrix == nullptr) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": device pointer tensor is null");
        }
        PageCopyPlan plan;
        if (num_layers == 0 || total_entries == 0) {
            return plan;
        }
        // Deduplicate (host_page_id, layer0_device_ptr) ONCE at the page level
        // before expanding across num_layers (~23x fewer unordered_set inserts
        // than per-layer pointer deduplication), preserving bit-exact copy-plan
        // ordering and semantics.
        const std::size_t total_pages_est = total_entries / num_layers;
        std::vector<std::pair<std::int32_t, std::size_t>> unique_slots;
        unique_slots.reserve(total_pages_est);
        std::unordered_set<CopyPointerPair, CopyPointerPairHash>
            seen_page_pairs;
        seen_page_pairs.reserve(total_pages_est);

        for (std::size_t seq_idx = 0; seq_idx < page_table.size(); ++seq_idx) {
            const auto& pages = page_table[seq_idx];
            if (pages.empty()) {
                continue;
            }
            const std::size_t host_offset =
                (host_page_offsets != nullptr) ? (*host_page_offsets)[seq_idx] : 0;
            if (host_offset > pages.size()) {
                std::ostringstream oss;
                oss << op_name << ": host_page_offset=" << host_offset
                    << " exceeds page_table length=" << pages.size()
                    << " for sequence index " << seq_idx;
                throw std::out_of_range(oss.str());
            }
            const std::size_t copy_pages = pages.size() - host_offset;
            if (copy_pages == 0) {
                continue;
            }
            const std::size_t seq_offset = sequence_offsets[seq_idx];
            for (std::size_t slot = 0; slot < copy_pages; ++slot) {
                const std::int32_t page_idx = pages[host_offset + slot];
                if (page_idx < 0) {
                    std::ostringstream oss;
                    oss << op_name << ": negative page index=" << page_idx;
                    throw std::out_of_range(oss.str());
                }
                const std::size_t column = seq_offset + slot;
                if (column >= row_stride) {
                    std::ostringstream oss;
                    oss << op_name
                        << ": pointer tensor columns insufficient for "
                           "sequence slot (column="
                        << column << ")";
                    throw std::out_of_range(oss.str());
                }
                const auto dest_raw_0 = device_ptr_matrix[column];
                if (dest_raw_0 == 0) {
                    std::ostringstream oss;
                    oss << op_name
                        << ": missing device pointer for sequence slot"
                        << " (column=" << column << ")";
                    throw std::runtime_error(oss.str());
                }
                const CopyPointerPair page_key{
                    static_cast<std::uintptr_t>(page_idx),
                    static_cast<std::uintptr_t>(dest_raw_0),
                };
                if (seen_page_pairs.insert(page_key).second) {
                    unique_slots.emplace_back(page_idx, column);
                }
            }
        }

        const std::size_t unique_entries = num_layers * unique_slots.size();
        plan.entries_per_layer = unique_slots.size();
        plan.host_sources.reserve(unique_entries);
        plan.device_dests.reserve(unique_entries);
        auto&& provider = std::forward<HostPtrProvider>(host_ptr_provider);
        for (std::size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
            const std::size_t layer_offset = layer_idx * row_stride;
            geometry.EnsureLayerBounds(layer_idx, kClassTag);
            for (const auto& [page_idx, column] : unique_slots) {
                const auto dest_raw =
                    device_ptr_matrix[layer_offset + column];
                if (dest_raw == 0) {
                    std::ostringstream oss;
                    oss << op_name
                        << ": missing device pointer for sequence slot"
                        << " (column=" << column << ")";
                    throw std::runtime_error(oss.str());
                }
                geometry.EnsurePageBounds(page_idx, kClassTag);
                auto* host_ptr = static_cast<uint8_t*>(
                    provider(layout, host_base, layer_idx, page_idx));
                auto* device_ptr = reinterpret_cast<uint8_t*>(
                    static_cast<std::uintptr_t>(dest_raw));
                plan.host_sources.emplace_back(host_ptr);
                plan.device_dests.emplace_back(device_ptr);
            }
        }
        return plan;
    }

    KVAsyncTask LaunchHostPageTableLoadToDevice(
        std::vector<std::vector<std::int32_t>> page_table,
        const std::vector<std::size_t>& page_counts,
        torch::Tensor k_device_ptrs,
        std::optional<torch::Tensor> v_device_ptrs,
        std::string_view op_name,
        std::chrono::high_resolution_clock::time_point prep_start) {
        const std::string op_name_text(op_name);
        const auto batch_size = page_table.size();
        if (batch_size == 0) {
            return LaunchAsyncTask([] {});
        }
        if (page_counts.size() != batch_size) {
            throw std::logic_error(op_name_text + ": page_counts size mismatch");
        }

        const auto max_sequence_pages =
            static_cast<std::size_t>(k_device_ptrs.size(2));
        std::vector<std::size_t> sequence_offsets(batch_size, 0);
        std::size_t total_pages = 0;
        for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
            const std::size_t requested = page_counts[seq_idx];
            if (requested > max_sequence_pages) {
                std::ostringstream oss;
                oss << op_name_text << ": requested pages " << requested
                    << " exceed provided pointer tensor capacity "
                    << max_sequence_pages << " for sequence index "
                    << seq_idx;
                throw std::out_of_range(oss.str());
            }
            if (requested > page_table[seq_idx].size()) {
                std::ostringstream oss;
                oss << op_name_text << ": requested pages " << requested
                    << " exceed resolved host pages "
                    << page_table[seq_idx].size()
                    << " for sequence index " << seq_idx;
                throw std::out_of_range(oss.str());
            }
            page_table[seq_idx].resize(requested);
            sequence_offsets[seq_idx] = total_pages;
            total_pages += requested;
        }

        if (total_pages == 0) {
            return LaunchAsyncTask([] {});
        }

        auto flattened_k_ptrs = FlattenActivePointerTensor(
            k_device_ptrs, sequence_offsets, page_counts, total_pages,
            "k_device_ptrs", op_name_text);

        std::optional<torch::Tensor> flattened_v_ptrs;
        if (v_device_ptrs.has_value()) {
            flattened_v_ptrs = FlattenActivePointerTensor(
                *v_device_ptrs, sequence_offsets, page_counts, total_pages,
                "v_device_ptrs", op_name_text);
        }

        return LaunchFlatHostPageTableLoadToDevice(
            std::move(page_table), std::move(sequence_offsets), total_pages,
            total_pages, std::move(flattened_k_ptrs),
            std::move(flattened_v_ptrs), {}, op_name, prep_start);
    }

    KVAsyncTask LaunchFlatHostPageTableLoadToDevice(
        std::vector<std::vector<std::int32_t>> page_table,
        std::vector<std::size_t> sequence_offsets, std::size_t total_pages,
        std::size_t row_stride, torch::Tensor flattened_k_ptrs,
        std::optional<torch::Tensor> flattened_v_ptrs,
        std::vector<torch::Tensor> keepalive_tensors, std::string_view op_name,
        std::chrono::high_resolution_clock::time_point prep_start,
        std::optional<torch::Tensor> host_page_offsets = std::nullopt) {
        const std::string op_name_text(op_name);
        std::vector<std::size_t> resolved_host_offsets;
        if (host_page_offsets.has_value()) {
            torch::Tensor offset_tensor = ValidateCpuTensor1D(
                std::move(*host_page_offsets), torch::kInt64,
                "host_page_offsets", op_name);
            if (static_cast<std::size_t>(offset_tensor.size(0)) !=
                page_table.size()) {
                std::ostringstream oss;
                oss << op_name_text << ": host_page_offsets length="
                    << offset_tensor.size(0)
                    << " does not match page_table length="
                    << page_table.size();
                throw std::out_of_range(oss.str());
            }
            resolved_host_offsets.resize(page_table.size(), 0);
            const auto* offset_data = offset_tensor.data_ptr<std::int64_t>();
            for (std::size_t seq_idx = 0; seq_idx < page_table.size();
                 ++seq_idx) {
                const std::int64_t raw_offset = offset_data[seq_idx];
                if (raw_offset < 0) {
                    std::ostringstream oss;
                    oss << op_name_text
                        << ": host_page_offsets must be non-negative (index="
                        << seq_idx << ", value=" << raw_offset << ')';
                    throw std::out_of_range(oss.str());
                }
                const auto offset = static_cast<std::size_t>(raw_offset);
                if (!page_table[seq_idx].empty() &&
                    offset > page_table[seq_idx].size()) {
                    std::ostringstream oss;
                    oss << op_name_text << ": host_page_offsets[" << seq_idx
                        << "]=" << offset << " exceeds host page table length="
                        << page_table[seq_idx].size();
                    throw std::out_of_range(oss.str());
                }
                resolved_host_offsets[seq_idx] = offset;
            }
        }
        const std::size_t num_layers = config_.num_layers;
        const std::size_t copy_entries = num_layers * total_pages;
        if (copy_entries == 0) {
            return LaunchAsyncTask([] {});
        }
        const auto kernel_limit =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (copy_entries > kernel_limit) {
            std::ostringstream oss;
            oss << op_name_text << ": num_pages=" << copy_entries
                << " exceeds kernel limit=" << kernel_limit;
            throw std::invalid_argument(oss.str());
        }

        const auto prep_end = std::chrono::high_resolution_clock::now();
        const double prep_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(prep_end -
                                                          prep_start)
                .count();
        logger_->debug(
            "Prepared {} (num_layers={}, total_pages={}, row_stride={}, prep_time_ms={:.3f})",
            op_name_text, num_layers, total_pages, row_stride, prep_ms);

        // On CUDA < 12.8 the UVA copy kernel reads its pointer arrays from
        // pinned host memory leased on the calling thread. On CUDA 12.8+ we
        // use copy-engine cudaMemcpy3DBatchAsync directly.
        std::shared_ptr<worker_detail::PinnedPointerSlotLease> pointer_lease;
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080
        pointer_lease = AcquirePinnedPointerSlots(
            kHasVCache && flattened_v_ptrs.has_value() ? 2 : 1, copy_entries);
#endif
        auto producer_event = RecordProducerEvent();
        return LaunchAsyncTask([
            device_index = device_index_,
            copy_stream_handle = CopyStreamHandle(CopyDirection::kHostToDevice),
            logger = logger_, backend_owner = backend_owner_,
            host_mapping = pinned_mapping_, layout = layout_, geometry = geometry_,
            host_base = backend_.DataBase(),
            event_pool = event_pool_,
            pointer_lease = std::move(pointer_lease),
            page_table = std::move(page_table),
            sequence_offsets = std::move(sequence_offsets),
            resolved_host_offsets = std::move(resolved_host_offsets),
            k_tensor = std::move(flattened_k_ptrs),
            v_tensor = std::move(flattened_v_ptrs),
            keepalive_tensors = std::move(keepalive_tensors),
            total_pages,
            row_stride,
            num_layers,
            copy_entries,
            op_name = op_name_text,
            producer_event]() mutable {
            const auto start = std::chrono::high_resolution_clock::now();
            c10::cuda::OptionalCUDAGuard device_guard(device_index);
            auto done_event = event_pool != nullptr
                                  ? event_pool->Acquire()
                                  : std::make_shared<worker_detail::ScopedCudaEvent>(
                                        logger);
            const auto cuda_stream = copy_stream_handle.stream();
            worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);
            drain_guard.track(host_mapping);
            drain_guard.track(backend_owner);
            if (pointer_lease != nullptr) {
                drain_guard.track(pointer_lease);
            }
            drain_guard.track(
                std::make_shared<decltype(k_tensor)>(k_tensor));
            drain_guard.track(
                std::make_shared<decltype(v_tensor)>(v_tensor));
            drain_guard.track(
                std::make_shared<decltype(keepalive_tensors)>(keepalive_tensors));
            WaitForProducerEvent(cuda_stream, *producer_event);
            const std::size_t k_page_bytes = layout.KPageBytes();
            if (k_page_bytes == 0) {
                return;
            }

            auto* k_dest_ptr = k_tensor.template data_ptr<std::int64_t>();
            const std::int64_t* v_dest_ptr =
                v_tensor.has_value()
                    ? v_tensor->data_ptr<std::int64_t>()
                    : nullptr;
            const auto* offsets_ptr =
                resolved_host_offsets.empty() ? nullptr : &resolved_host_offsets;
            auto build_plan = [&](const std::int64_t* dest_ptrs,
                                  auto&& host_ptr_provider) {
                if (dest_ptrs == nullptr) {
                    throw std::invalid_argument(op_name +
                                                ": null device pointers");
                }
                return BuildPageCopyPlan(
                    layout, host_base, geometry,
                    page_table, sequence_offsets, num_layers, row_stride,
                    copy_entries, dest_ptrs,
                    std::forward<decltype(host_ptr_provider)>(
                        host_ptr_provider),
                    op_name, offsets_ptr);
            };

            const auto k_plan = build_plan(
                k_dest_ptr,
                [](const Layout& plan_layout, std::byte* base,
                   std::size_t layer_idx, std::int32_t page_idx) -> void* {
                    return plan_layout.KPageAddress(base, layer_idx, page_idx);
                });
            const auto plan_end = std::chrono::high_resolution_clock::now();
            const double plan_ms =
                std::chrono::duration_cast<
                    std::chrono::duration<double, std::milli>>(plan_end -
                                                              start)
                    .count();
            logger->debug(
                "Built {} K copy plan (num_layers={}, total_pages={}, plan_time_ms={:.3f})",
                op_name, num_layers, total_pages, plan_ms);

            std::optional<PageCopyPlan> v_plan;
            if constexpr (kHasVCache) {
                if (v_dest_ptr != nullptr) {
                    v_plan = build_plan(
                        v_dest_ptr,
                        [](const Layout& plan_layout, std::byte* base,
                           std::size_t layer_idx, std::int32_t page_idx) -> void* {
                            return plan_layout.template VPageAddress<>(
                                base, layer_idx, page_idx);
                        });
                }
            }

            drain_guard.arm();
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = false;
            }
            LaunchPlanToDevice(k_plan, pointer_lease, 0, copy_entries,
                               k_page_bytes, cuda_stream);

            if constexpr (kHasVCache) {
                if (v_plan.has_value()) {
                    const std::size_t v_page_bytes = layout.VPageBytes();
                    LaunchPlanToDevice(*v_plan, pointer_lease, 1, copy_entries,
                                       v_page_bytes, cuda_stream);
                }
            }

            logger->debug(
                "{} completed (num_layers={}, total_pages={}, k_page_bytes={})",
                op_name, num_layers, total_pages, k_page_bytes);
            SynchronizeWithEvent(cuda_stream, *done_event, drain_guard);
            if (pointer_lease != nullptr) {
                pointer_lease->release_to_pool = true;
            }
        });
    }

    torch::Tensor ValidateCpuTensor1D(torch::Tensor tensor,
                                      torch::ScalarType dtype,
                                      std::string_view tensor_name,
                                      std::string_view op_name) const {
        if (tensor.device().type() != torch::kCPU) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be on CPU (got device " << tensor.device().str()
                << ")";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.dim() != 1) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name << " must be 1-D";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.scalar_type() != dtype) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name << " must have dtype "
                << c10::toString(dtype) << " (got "
                << c10::toString(tensor.scalar_type()) << ")";
            throw std::invalid_argument(oss.str());
        }
        if (!tensor.is_contiguous()) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name << " must be contiguous";
            throw std::invalid_argument(oss.str());
        }
        return tensor;
    }

    torch::Tensor ValidatePointerMatrix(torch::Tensor tensor,
                                        std::string_view tensor_name,
                                        std::string_view op_name) const {
        if (tensor.device().type() != torch::kCPU) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name << " must reside on CPU (got "
                << tensor.device().str() << ')';
            throw std::invalid_argument(oss.str());
        }
        if (tensor.scalar_type() != torch::kInt64) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must have dtype int64 (got "
                << c10::toString(tensor.scalar_type()) << ')';
            throw std::invalid_argument(oss.str());
        }
        if (tensor.dim() != 2) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be 2-D (got dim=" << tensor.dim() << ')';
            throw std::invalid_argument(oss.str());
        }
        if (!tensor.is_contiguous()) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name << " must be contiguous";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.size(0) != static_cast<long>(config_.num_layers)) {
            std::ostringstream oss;
            oss << op_name << ": first dimension of " << tensor_name
                << " must equal num_layers (" << tensor.size(0)
                << " != " << config_.num_layers << ')';
            throw std::out_of_range(oss.str());
        }
        return tensor;
    }

    torch::Tensor ValidatePointerTensor3D(
        torch::Tensor tensor, std::string_view tensor_name,
        std::size_t expected_sequences, std::string_view op_name) const {
        if (tensor.device().type() != torch::kCPU) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must reside on CPU (got " << tensor.device().str()
                << ')';
            throw std::invalid_argument(oss.str());
        }
        if (tensor.scalar_type() != torch::kInt64) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must have dtype int64 (got "
                << c10::toString(tensor.scalar_type()) << ')';
            throw std::invalid_argument(oss.str());
        }
        if (!tensor.is_contiguous()) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be contiguous";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.dim() != 3) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be 3-D (got dim=" << tensor.dim() << ')';
            throw std::invalid_argument(oss.str());
        }
        if (tensor.size(0) != static_cast<long>(config_.num_layers)) {
            std::ostringstream oss;
            oss << op_name << ": first dimension of " << tensor_name
                << " must equal num_layers";
            throw std::out_of_range(oss.str());
        }
        if (tensor.size(1) != static_cast<long>(expected_sequences)) {
            std::ostringstream oss;
            oss << op_name << ": second dimension of " << tensor_name
                << " must equal sequence count (expected "
                << expected_sequences << ", got " << tensor.size(1)
                << ')';
            throw std::out_of_range(oss.str());
        }
        return tensor;
    }

    torch::Tensor ValidatePageIdTensor2D(
        torch::Tensor tensor, std::string_view tensor_name,
        std::string_view op_name) const {
        if (tensor.device().type() != torch::kCPU) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must reside on CPU (got " << tensor.device().str()
                << ')';
            throw std::invalid_argument(oss.str());
        }
        if (tensor.scalar_type() != torch::kInt64 &&
            tensor.scalar_type() != torch::kInt32) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must have dtype int32 or int64 (got "
                << c10::toString(tensor.scalar_type()) << ')';
            throw std::invalid_argument(oss.str());
        }
        if (!tensor.is_contiguous()) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be contiguous";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.dim() != 2) {
            std::ostringstream oss;
            oss << op_name << ": " << tensor_name
                << " must be 2-D (got dim=" << tensor.dim() << ')';
            throw std::invalid_argument(oss.str());
        }
        return tensor;
    }

    torch::Tensor ValidatePageCountTensor(
        torch::Tensor tensor, std::size_t expected_length,
        std::string_view op_name) const {
        if (tensor.device().type() != torch::kCPU) {
            std::ostringstream oss;
            oss << op_name << ": active_page_counts must reside on CPU";
            throw std::invalid_argument(oss.str());
        }
        if (!tensor.is_contiguous()) {
            std::ostringstream oss;
            oss << op_name
                << ": active_page_counts must be contiguous";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.dim() != 1) {
            std::ostringstream oss;
            oss << op_name
                << ": active_page_counts must be 1-D";
            throw std::invalid_argument(oss.str());
        }
        if (tensor.size(0) != static_cast<long>(expected_length)) {
            std::ostringstream oss;
            oss << op_name << ": active_page_counts length="
                << tensor.size(0)
                << " does not match sequence_ids length="
                << expected_length;
            throw std::out_of_range(oss.str());
        }
        if (tensor.scalar_type() != torch::kInt64 &&
            tensor.scalar_type() != torch::kInt32) {
            std::ostringstream oss;
            oss << op_name
                << ": active_page_counts must have dtype int32 or int64";
            throw std::invalid_argument(oss.str());
        }
        return tensor;
    }

    std::vector<std::size_t> TensorToSizeVector(
        const torch::Tensor& tensor, std::string_view tensor_name,
        std::string_view op_name) const {
        const auto length = static_cast<std::size_t>(tensor.size(0));
        std::vector<std::size_t> values(length, 0);
        if (tensor.scalar_type() == torch::kInt64) {
            const auto* data = tensor.data_ptr<std::int64_t>();
            for (std::size_t idx = 0; idx < length; ++idx) {
                const auto value = data[idx];
                if (value < 0) {
                    std::ostringstream oss;
                    oss << op_name << ": " << tensor_name
                        << " must be non-negative (index=" << idx
                        << ", value=" << value << ')';
                    throw std::out_of_range(oss.str());
                }
                values[idx] = static_cast<std::size_t>(value);
            }
            return values;
        }
        const auto* data = tensor.data_ptr<std::int32_t>();
        for (std::size_t idx = 0; idx < length; ++idx) {
            const auto value = data[idx];
            if (value < 0) {
                std::ostringstream oss;
                oss << op_name << ": " << tensor_name
                    << " must be non-negative (index=" << idx
                    << ", value=" << value << ')';
                throw std::out_of_range(oss.str());
            }
            values[idx] = static_cast<std::size_t>(value);
        }
        return values;
    }

    std::vector<std::vector<std::int32_t>> TensorToPageTable(
        const torch::Tensor& tensor,
        const std::vector<std::size_t>& page_counts,
        std::string_view op_name) const {
        const auto batch_size = static_cast<std::size_t>(tensor.size(0));
        const auto max_pages = static_cast<std::size_t>(tensor.size(1));
        if (batch_size != page_counts.size()) {
            throw std::logic_error(std::string(op_name) +
                                   ": page_counts size mismatch");
        }
        std::vector<std::vector<std::int32_t>> page_table(batch_size);
        auto read_value = [&](std::size_t index) -> std::int64_t {
            if (tensor.scalar_type() == torch::kInt64) {
                return tensor.data_ptr<std::int64_t>()[index];
            }
            return tensor.data_ptr<std::int32_t>()[index];
        };
        for (std::size_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
            const std::size_t count = page_counts[seq_idx];
            if (count > max_pages) {
                std::ostringstream oss;
                oss << op_name << ": host_page_ids lacks capacity for "
                    << "sequence index " << seq_idx;
                throw std::out_of_range(oss.str());
            }
            auto& pages = page_table[seq_idx];
            pages.reserve(count);
            const std::size_t row_offset = seq_idx * max_pages;
            for (std::size_t slot = 0; slot < count; ++slot) {
                const std::int64_t value = read_value(row_offset + slot);
                if (value < 0 ||
                    value >
                        static_cast<std::int64_t>(
                            std::numeric_limits<std::int32_t>::max())) {
                    std::ostringstream oss;
                    oss << op_name << ": invalid host page id " << value
                        << " at sequence index " << seq_idx << " slot "
                        << slot;
                    throw std::out_of_range(oss.str());
                }
                const auto page_idx = static_cast<std::int32_t>(value);
                geometry_.EnsurePageBounds(page_idx, op_name);
                pages.push_back(page_idx);
            }
        }
        return page_table;
    }

    torch::Tensor FlattenActivePointerTensor(
        const torch::Tensor& tensor,
        const std::vector<std::size_t>& sequence_offsets,
        const std::vector<std::size_t>& page_counts,
        std::size_t total_pages, std::string_view tensor_name,
        std::string_view op_name) const {
        if (total_pages == 0) {
            throw std::logic_error(std::string(op_name) +
                                   ": total_pages must be > 0");
        }
        const auto seq_count = static_cast<std::size_t>(tensor.size(1));
        if (seq_count != page_counts.size()) {
            throw std::logic_error(std::string(op_name) +
                                   ": page_counts size mismatch");
        }
        const auto max_pages = static_cast<std::size_t>(tensor.size(2));
        auto result = torch::empty(
            {tensor.size(0), static_cast<long>(total_pages)},
            tensor.options());
        const auto num_layers = static_cast<std::size_t>(tensor.size(0));
        const auto* src = tensor.data_ptr<std::int64_t>();
        auto* dst = result.data_ptr<std::int64_t>();
        const std::size_t layer_stride = seq_count * max_pages;
        const std::size_t seq_stride = max_pages;
        for (std::size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
            const auto* layer_src = src + layer_idx * layer_stride;
            auto* layer_dst = dst + layer_idx * total_pages;
            for (std::size_t seq_idx = 0; seq_idx < seq_count; ++seq_idx) {
                const auto count = page_counts[seq_idx];
                if (count == 0) {
                    continue;
                }
                if (count > max_pages) {
                    std::ostringstream oss;
                    oss << op_name << ": " << tensor_name
                        << " lacks capacity for sequence index " << seq_idx;
                    throw std::out_of_range(oss.str());
                }
                const auto seq_offset = sequence_offsets[seq_idx];
                if (seq_offset + count > total_pages) {
                    throw std::logic_error(std::string(op_name) +
                                           ": sequence offsets overflow");
                }
                const auto* seq_src = layer_src + seq_idx * seq_stride;
                auto* seq_dst = layer_dst + seq_offset;
                for (std::size_t slot = 0; slot < count; ++slot) {
                    const auto value = seq_src[slot];
                    if (value == 0) {
                        std::ostringstream oss;
                        oss << op_name << ": " << tensor_name
                            << " contains null pointer for sequence index "
                            << seq_idx << " slot " << slot;
                        throw std::runtime_error(oss.str());
                    }
                    seq_dst[slot] = value;
                }
            }
        }
        return result;
    }

    std::vector<std::int64_t> TensorToInt64Vector(
        const torch::Tensor& tensor) const {
        const auto length = static_cast<std::size_t>(tensor.size(0));
        std::vector<std::int64_t> values(length);
        if (length == 0) {
            return values;
        }
        const auto* data = tensor.data_ptr<std::int64_t>();
        std::copy(data, data + length, values.begin());
        return values;
    }

    std::size_t ValidateKTensorShape(const torch::Tensor& tensor,
                                     std::size_t expected_batch) const {
        ValidateCudaTensor(tensor);
        EnsureContiguousTensor(tensor, "K tensor");
        if (tensor.dim() != 4) {
            throw std::invalid_argument(
                "Expected K tensor with shape [B, T, H, D]");
        }
        if (static_cast<std::size_t>(tensor.size(0)) != expected_batch) {
            throw std::invalid_argument(
                "Batch size of K tensor does not match sequence_ids");
        }
        if (tensor.size(2) != static_cast<long>(config_.num_k_heads) ||
            tensor.size(3) !=
                static_cast<long>(geometry_.ExpectedKHeadDim())) {
            throw std::invalid_argument(
                "K tensor head dimensions do not match configuration");
        }
        if (tensor.element_size() !=
            static_cast<int64_t>(config_.k_element_size_bytes)) {
            throw std::invalid_argument(
                "K tensor element size does not match configuration");
        }
        return static_cast<std::size_t>(tensor.size(1));
    }

    // The quantized source convention: a page-split K tensor ALWAYS travels
    // with its fp32 per-token scales as a second contiguous tensor, and an
    // AoS cache NEVER accepts one. Both directions are enforced so a caller
    // that forgets the scales (or sends them to the wrong pool) fails loud
    // instead of leaving a page's scale region at its previous contents.
    std::optional<torch::Tensor> PrepareScaleTensor(
        std::optional<torch::Tensor> scale_tensor, std::size_t expected_tokens,
        std::string_view op_name) const {
        if (!geometry_.IsPageSplit()) {
            if (scale_tensor.has_value()) {
                std::ostringstream oss;
                oss << op_name
                    << ": scale_tensor provided but this host KV region is "
                       "not page-split (page_format="
                    << ToString(config_.page_format) << ")";
                throw std::invalid_argument(oss.str());
            }
            return std::nullopt;
        }
        if (!scale_tensor.has_value()) {
            std::ostringstream oss;
            oss << op_name
                << ": page-split host KV requires scale_tensor alongside the "
                   "quantized K tensor";
            throw std::invalid_argument(oss.str());
        }
        const torch::Tensor& scales = *scale_tensor;
        ValidateCudaTensor(scales);
        EnsureContiguousTensor(scales, "scale tensor");
        if (scales.scalar_type() != torch::kFloat32) {
            std::ostringstream oss;
            oss << op_name << ": scale_tensor must have dtype float32 (got "
                << c10::toString(scales.scalar_type()) << ')';
            throw std::invalid_argument(oss.str());
        }
        if (static_cast<std::size_t>(scales.element_size()) !=
            geometry_.ScaleTokenBytes()) {
            std::ostringstream oss;
            oss << op_name << ": scale_tensor element size "
                << scales.element_size() << " does not match the page's "
                << geometry_.ScaleTokenBytes() << " scale bytes per token";
            throw std::invalid_argument(oss.str());
        }
        if (static_cast<std::size_t>(scales.numel()) != expected_tokens) {
            std::ostringstream oss;
            oss << op_name << ": scale_tensor holds " << scales.numel()
                << " scales but " << expected_tokens
                << " tokens are being written";
            throw std::invalid_argument(oss.str());
        }
        return scale_tensor;
    }

    std::size_t ValidatePackedKTensorShape(const torch::Tensor& tensor) const {
        ValidateCudaTensor(tensor);
        EnsureContiguousTensor(tensor, "packed K tensor");
        if (tensor.dim() != 3) {
            throw std::invalid_argument(
                "Expected packed K tensor with shape [T, H, D]");
        }
        if (tensor.size(1) != static_cast<long>(config_.num_k_heads) ||
            tensor.size(2) !=
                static_cast<long>(geometry_.ExpectedKHeadDim())) {
            throw std::invalid_argument(
                "Packed K tensor head dimensions do not match configuration");
        }
        if (tensor.element_size() !=
            static_cast<int64_t>(config_.k_element_size_bytes)) {
            throw std::invalid_argument(
                "Packed K tensor element size does not match configuration");
        }
        return static_cast<std::size_t>(tensor.size(0));
    }

    template <bool Enabled = Layout::kHasVCache>
    std::enable_if_t<Enabled, void> ValidateVTensorShape(
        const torch::Tensor& tensor, std::size_t expected_batch,
        std::size_t expected_tokens) const {
        ValidateCudaTensor(tensor);
        EnsureContiguousTensor(tensor, "V tensor");
        if (tensor.dim() != 4) {
            throw std::invalid_argument(
                "Expected V tensor with shape [B, T, H, D]");
        }
        if (static_cast<std::size_t>(tensor.size(0)) != expected_batch) {
            throw std::invalid_argument(
                "Batch size of V tensor does not match sequence_ids");
        }
        if (static_cast<std::size_t>(tensor.size(1)) != expected_tokens) {
            throw std::invalid_argument(
                "Token dimension of V tensor does not match K tensor");
        }
        if (tensor.size(2) != static_cast<long>(config_.num_v_heads) ||
            tensor.size(3) != static_cast<long>(config_.v_head_dim)) {
            throw std::invalid_argument(
                "V tensor head dimensions do not match configuration");
        }
        if (tensor.element_size() !=
            static_cast<int64_t>(config_.v_element_size_bytes)) {
            throw std::invalid_argument(
                "V tensor element size does not match configuration");
        }
    }

    template <bool Enabled = Layout::kHasVCache>
    std::enable_if_t<!Enabled, void> ValidateVTensorShape(const torch::Tensor&,
                                                          std::size_t,
                                                          std::size_t) const {
        throw std::logic_error("V cache is disabled for this worker view");
    }

    template <bool Enabled = Layout::kHasVCache>
    std::enable_if_t<Enabled, void> ValidatePackedVTensorShape(
        const torch::Tensor& tensor, std::size_t expected_tokens) const {
        ValidateCudaTensor(tensor);
        EnsureContiguousTensor(tensor, "packed V tensor");
        if (tensor.dim() != 3) {
            throw std::invalid_argument(
                "Expected packed V tensor with shape [T, H, D]");
        }
        if (static_cast<std::size_t>(tensor.size(0)) != expected_tokens) {
            throw std::invalid_argument(
                "Packed V tensor token dimension does not match K tensor");
        }
        if (tensor.size(1) != static_cast<long>(config_.num_v_heads) ||
            tensor.size(2) != static_cast<long>(config_.v_head_dim)) {
            throw std::invalid_argument(
                "Packed V tensor head dimensions do not match configuration");
        }
        if (tensor.element_size() !=
            static_cast<int64_t>(config_.v_element_size_bytes)) {
            throw std::invalid_argument(
                "Packed V tensor element size does not match configuration");
        }
    }

    template <bool Enabled = Layout::kHasVCache>
    std::enable_if_t<!Enabled, void> ValidatePackedVTensorShape(
        const torch::Tensor&, std::size_t) const {
        throw std::logic_error("V cache is disabled for this worker view");
    }

    template <typename Map>
    static auto RequireSequenceLengthIterator(Map& sequence_lengths,
                                              std::int64_t sequence_id,
                                              std::string_view op_name)
        -> decltype(sequence_lengths.find(sequence_id)) {
        const auto it = sequence_lengths.find(sequence_id);
        if (it == sequence_lengths.end()) {
            std::ostringstream oss;
            oss << op_name << ": missing sequence length for sequence "
                << sequence_id;
            throw std::out_of_range(oss.str());
        }
        return it;
    }

    template <typename Fn>
    static void ForEachPageChunk(
        std::size_t tokens_per_page, const std::vector<std::int32_t>& pages,
        std::size_t start_token, std::size_t num_tokens, Fn&& fn) {
        if (num_tokens == 0) {
            return;
        }
        std::size_t tokens_remaining = num_tokens;
        std::size_t token_cursor = start_token;
        while (tokens_remaining > 0) {
            const std::size_t page_slot = token_cursor / tokens_per_page;
            const std::size_t page_offset = token_cursor % tokens_per_page;
            if (page_slot >= pages.size()) {
                throw std::out_of_range(
                    "Page table is too small for requested tokens");
            }
            const std::size_t chunk_tokens =
                std::min(tokens_remaining, tokens_per_page - page_offset);
            fn(pages[page_slot], page_offset, chunk_tokens,
               token_cursor - start_token);
            token_cursor += chunk_tokens;
            tokens_remaining -= chunk_tokens;
        }
    }

    template <typename Fn>
    KVAsyncTask LaunchAsyncTask(Fn&& fn) const {
        auto future = async_worker_.Submit(std::forward<Fn>(fn));
        const std::uint64_t id =
            task_id_counter_.fetch_add(1, std::memory_order_relaxed) + 1;
        return KVAsyncTask{id, std::move(future)};
    }

    static void SynchronizeWithEvent(
        cudaStream_t stream, worker_detail::ScopedCudaEvent& event,
        worker_detail::CopyStreamDrainGuard& drain_guard) {
        // The caller acquires the event before enqueue. On event failure,
        // drain the copy stream before the future can report an exception.
        CUDA_CHECK(cudaEventRecord(event.get(), stream));
        CUDA_CHECK(cudaEventSynchronize(event.get()));
        drain_guard.disarm();
    }

    // Record the calling thread's current stream position so a copy stream
    // can be ordered behind every kernel enqueued before this call. The copy
    // streams come from the PyTorch pool and are cudaStreamNonBlocking: they
    // never synchronise implicitly with the legacy default stream, and the
    // worker runs the model on that stream, whose handle is cudaStream_t 0.
    // The previous helper skipped the wait for a null handle, so the d2h
    // memcpy could read a KV buffer before the kernel producing it ran (the
    // first sequence offloaded per MLA layer got the buffer's previous
    // contents; garbage after a re-configure) and the h2d page load could
    // land before the K-cache memset and be zeroed. Record here, on the
    // issuing thread, not on the task thread.
    std::shared_ptr<worker_detail::ScopedCudaEvent> RecordProducerEvent() const {
        c10::cuda::OptionalCUDAGuard guard(device_index_);
        auto event = event_pool_ != nullptr
                         ? event_pool_->Acquire()
                         : std::make_shared<worker_detail::ScopedCudaEvent>(
                               logger_);
        const auto stream =
            at::cuda::getCurrentCUDAStream(device_index_).stream();
        CUDA_CHECK(cudaEventRecord(event->get(), stream));
        return event;
    }

    static void WaitForProducerEvent(
        cudaStream_t consumer_stream,
        const worker_detail::ScopedCudaEvent& event) {
        CUDA_CHECK(cudaStreamWaitEvent(consumer_stream, event.get(), 0));
    }

    HostPagedKVConfig config_;
    HostPagedKVGeometry geometry_;
    Layout layout_;
    std::shared_ptr<HostPagedKVBackend> backend_owner_;
    HostPagedKVBackend& backend_;
    std::shared_ptr<spdlog::logger> logger_;
    bool pinned_registered_ = false;
    void* pinned_base_ = nullptr;
    std::size_t pinned_bytes_ = 0;
    std::shared_ptr<worker_detail::PinnedHostMapping> pinned_mapping_;
    int device_index_ = -1;
    // Submission and shutdown are serialized on the issuing thread; tasks
    // own their snapshots and never access this state.
    bool shutdown_ = false;
    bool copy_streams_ready_ = false;
    std::optional<at::cuda::CUDAStream> h2d_stream_;
    std::optional<at::cuda::CUDAStream> d2h_stream_;
    std::shared_ptr<worker_detail::DecodeDmaStagingPool> decode_staging_pool_;
    std::shared_ptr<worker_detail::PinnedPointerSlotPool> pointer_slot_pool_;
    std::shared_ptr<worker_detail::CudaEventPool> event_pool_;
    mutable worker_detail::PersistentAsyncWorker async_worker_;
    HostKVPageTable page_table_;

    inline static std::atomic<std::uint64_t> task_id_counter_{0};
};

using DefaultHostPagedKVWorkerView = HostPagedKVWorkerView<HostKVMode::kMHA>;
using MLAHostPagedKVWorkerView = HostPagedKVWorkerView<HostKVMode::kMLA>;
using MappedDefaultHostPagedKVWorkerView =
    HostPagedKVWorkerView<HostKVMode::kMHA, HostPagedKVLayout<HostKVMode::kMHA>,
                          VectorLayerMapper>;
using MappedMLAHostPagedKVWorkerView =
    HostPagedKVWorkerView<HostKVMode::kMLA, HostPagedKVLayout<HostKVMode::kMLA>,
                          VectorLayerMapper>;

}  // namespace batchgen::kv

#endif  // HOST_PAGED_KV_WORKER_VIEW_H_
