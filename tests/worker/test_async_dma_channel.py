"""Failed DMA sources stay owned after retirement and native event errors drain."""

import gc
import re
import shutil
import subprocess
import weakref
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel


class Tensor:
    """Weak-referenceable stand-in that must never be compared by value."""

    def __eq__(self, other):
        raise AssertionError("keepalives must use object identity")


@pytest.mark.parametrize("failure", [None, "returned", "raised"])
def test_retired_offload_retains_only_failed_sources_and_tasks(failure):
    class Task(Future):
        def exception(self, timeout=0):
            error = super().exception(timeout=timeout)
            if failure == "raised" and error is not None:
                raise error
            return error

    channel = DecodeRoundAsyncChannel()
    sources = [Tensor(), Tensor()]
    refs = [weakref.ref(source) for source in sources]
    tasks = [Task(), Task()]
    for task in tasks:
        task.native_resource = Tensor()
    task_refs = [weakref.ref(task) for task in tasks]
    native_refs = [weakref.ref(task.native_resource) for task in tasks]
    channel.record_offload_events(
        step_id=0, batch_key=(1,), row_epochs=(2,),
        primary_event=SimpleNamespace(query=lambda: True),
        tasks=tasks, keepalive_tensors=(*sources, None),
    )
    if failure is not None:
        tasks[0].set_exception(RuntimeError("offload failed"))
    else:
        tasks[0].set_result(None)
    tasks[1].set_result(None)
    del sources, tasks, task
    retired = channel.poll_retired_offloads()
    assert len(retired) == 1 and retired[0].task_count == 2
    assert not channel.has_pending_offload_slots()
    gc.collect()
    if failure is not None:
        assert all(ref() is not None for ref in refs + task_refs + native_refs)
        assert len(channel.failed_offload_keepalives) == len(refs + task_refs)
        assert all(held is ref() for held, ref in zip(
            channel.failed_offload_keepalives, refs + task_refs,
        ))
        assert all(task_ref().native_resource is native_ref()
                   for task_ref, native_ref in zip(task_refs, native_refs))
        assert channel.take_deferred_wait_errors() == ("offload step 0: offload failed",)
        assert channel.needs_shutdown_quiesce()
        with pytest.raises(RuntimeError):
            channel.reset_round()
        gc.collect()
        assert all(ref() is not None for ref in refs + task_refs + native_refs)
    else:
        assert all(ref() is None for ref in refs + task_refs + native_refs)
        assert channel.failed_offload_keepalives == ()
        assert not channel.needs_shutdown_quiesce()
        channel.reset_round()


@pytest.mark.parametrize("failed", [False, True])
def test_append_sources_and_native_tasks_survive_clear_only_on_failure(failed):
    channel = DecodeRoundAsyncChannel()
    source = Tensor()
    ref = weakref.ref(source)
    tasks = [Future(), Future()]
    for task in tasks:
        task.native_resource = Tensor()
        channel.record_kv_append(task)
    task_refs = [weakref.ref(task) for task in tasks]
    native_refs = [weakref.ref(task.native_resource) for task in tasks]
    channel.record_kv_append(None, source, None)
    del source, task, tasks
    if failed:
        assert channel.retain_failed_kv_append_keepalives() == 1
    snapshot = channel.failed_offload_keepalives
    assert isinstance(snapshot, tuple)
    with pytest.raises(AttributeError):
        channel.failed_offload_keepalives = ()
    del snapshot
    channel.clear_pending_kv_appends()
    assert channel.retain_failed_kv_append_keepalives() == 0
    assert not channel.has_pending_kv_appends()
    assert not channel.deferred_kv_append_wait_errors
    assert not channel.failed_offload_epochs
    gc.collect()
    if not failed:
        assert all(ref() is None for ref in [ref, *task_refs, *native_refs])
        assert channel.failed_offload_keepalives == ()
        channel.reset_round()
        return
    assert ref() is not None
    assert channel.failed_offload_keepalives[0] is ref()
    assert len(channel.failed_offload_keepalives) == 3
    assert all(held is task_ref() for held, task_ref in zip(
        channel.failed_offload_keepalives[1:], task_refs,
    ))
    assert all(task_ref().native_resource is native_ref()
               for task_ref, native_ref in zip(task_refs, native_refs))
    assert channel.needs_shutdown_quiesce()
    with pytest.raises(RuntimeError, match="failed offload keepalives"):
        channel.reset_round()
    gc.collect()
    assert all(ref() is not None for ref in [ref, *task_refs, *native_refs])


def test_deferred_errors_alone_refuse_reset():
    channel = DecodeRoundAsyncChannel()
    channel.record_deferred_wait_errors(["append failed"])
    with pytest.raises(RuntimeError, match="deferred KV append errors"):
        channel.reset_round()
    assert channel.take_deferred_wait_errors() == ("append failed",)
    channel.reset_round()


NATIVE_HEADER = Path(__file__).resolve().parents[2] / "core/KV_Storage/host_paged_kv_worker_view.h"


def _native_source():
    # Ignore comments and string literals when checking C++ scopes and calls.
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"',
                  lambda match: " " * len(match[0]), NATIVE_HEADER.read_text(), flags=re.S)


def _braced_body(source, start):
    assert source[start] == "{"
    depth = 0
    for end in range(start, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if depth == 0:
            return source[start + 1:end]
    raise AssertionError("unclosed C++ scope")


def _async_lambdas(source):
    for launch in re.finditer(r"return LaunchAsyncTask\s*\(\s*\[", source):
        signature = re.search(r"\]\s*(?:\(\)\s*)?(?:mutable\s*)?\{",
                              source[launch.end():])
        assert signature is not None
        body_start = launch.end() + signature.end() - 1
        body = _braced_body(source, body_start)
        capture = source[launch.end():launch.end() + signature.start()]
        end = body_start + len(body) + 2
        yield capture, body, (launch.start(), end)


def test_native_shutdown_rejects_all_async_submissions_before_reading_state():
    source = _native_source()
    methods = list(re.finditer(r"KVAsyncTask (Async\w+)\([^{}]*\)\s*\{", source))
    assert len(methods) == 11
    for method in methods:
        body = _braced_body(source, method.end() - 1)
        assert body.lstrip().startswith("EnsureNotShutDown(")
    for signature in (r"void Shutdown\(\)", r"~HostPagedKVWorkerView\(\)"):
        method = re.search(signature + r"\s*\{", source)
        assert method is not None
        assert _braced_body(source, method.end() - 1).lstrip().startswith("shutdown_ = true;")
    assert "bool shutdown_ = false;" in source
    init = re.search(r"void Initialize\([^{}]*\)\s*\{", source)
    assert init is not None
    assert "shutdown_ = false;" in _braced_body(source, init.end() - 1)
    ensure = re.search(r"void EnsureNotShutDown\([^{}]*\) const\s*\{", source)
    assert ensure is not None
    body = _braced_body(source, ensure.end() - 1)
    assert "if (shutdown_)" in body and "throw std::runtime_error(" in body


def test_all_native_async_copies_track_resources_and_arm_before_enqueue():
    source = _native_source()
    lambdas = list(_async_lambdas(source))
    assert all(not re.search(r"\bthis\b", capture + body)
               for capture, body, _ in lambdas)
    assert all("page_table_.Pages(" not in body for _, body, _ in lambdas)
    copy_bodies = [body for _, body, _ in lambdas if "CopyStreamDrainGuard" in body]
    assert len(copy_bodies) == 6
    assert len(re.findall(r"\bSynchronizeWithEvent\s*\(", source)) == 7
    launch_names = set()
    owned_resources = (
        ("pointer_slots", "batch"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("pointer_slots", "entries"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("pointer_slots", "k_tensor", "v_tensor"),
    )
    for body, resources in zip(copy_bodies, owned_resources):
        event = "worker_detail::ScopedCudaEvent done_event(logger);"
        assert body.count(event) == 1
        event_pos = body.index(event)
        assert body.index("OptionalCUDAGuard") < event_pos < body.index("copy_stream_handle.stream()")
        prefix = body[:event_pos]
        assert prefix.count("{") == prefix.count("}")  # outside every loop/branch
        guard = "worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);"
        assert body.count(guard) == 1
        guard_pos = body.index(guard)
        prefix = body[:guard_pos]
        assert prefix.count("{") == prefix.count("}")
        arm = body.index("drain_guard.arm();")
        assert event_pos < guard_pos < arm
        assert "drain_guard.disarm()" not in body
        assert "drain_guard.track(host_mapping);" in body[guard_pos:arm]
        assert "drain_guard.track(backend_owner);" in body[guard_pos:arm]
        for resource in resources:
            assert (f"drain_guard.track(std::make_shared<decltype({resource})>"
                    f"({resource}));") in re.sub(r"\s+", "", body[guard_pos:arm])
        assert "drain_guard.track(" not in body[arm:]
        copies = list(re.finditer(
            r"\b(cudaMemcpyAsync|EnqueueCopy|LaunchPlanFromPinned|LaunchUvaPageCopyKernel)\s*\(", body,
        ))
        assert copies
        launch_names.update(copy[1] for copy in copies)
        sync = re.search(
            r"SynchronizeWithEvent\(cuda_stream,\s*done_event,\s*drain_guard\)", body,
        )
        assert sync is not None
        assert all(arm < copy.start() < sync.start() for copy in copies)
        assert re.fullmatch(
            r"\s*(?:worker_detail::)?",
            body[arm + len("drain_guard.arm();"):copies[0].start()],
        )
    assert {"EnqueueCopy", "LaunchPlanFromPinned", "LaunchUvaPageCopyKernel"} <= launch_names


def test_native_copy_guard_checks_drain_and_retains_resources_on_failure():
    source = _native_source()
    guard = re.search(r"struct CopyStreamDrainGuard\s*\{", source)
    assert guard is not None
    body = _braced_body(source, guard.end() - 1)
    destructor = re.search(r"~CopyStreamDrainGuard\(\) noexcept\s*\{", body)
    assert destructor is not None
    drain = _braced_body(body, destructor.end() - 1)
    assert re.fullmatch(
        r"\s*if \(!armed\) return;\s*"
        r"const cudaError_t err = cudaStreamSynchronize\(stream\);\s*"
        r"if \(err != cudaSuccess\) \{\s*"
        r"RetainUndrainedCopyResources\(std::move\(pin_on_undrained\)\);\s*\}\s*",
        drain,
    )
    assert not re.search(r"\(void\)\s*cudaStreamSynchronize", source)
    assert "std::static_pointer_cast<void>(ptr)" in body
    assert "pin_on_undrained.clear();" in body
    sink = re.search(r"inline void RetainUndrainedCopyResources\([^)]*\)\s*\{", source)
    assert sink is not None
    retained = _braced_body(source, sink.end() - 1)
    assert "static std::mutex mu;" in retained
    assert "new std::vector<std::shared_ptr<void>>()" in retained
    assert retained.index("std::lock_guard<std::mutex> lock(mu);") < retained.index(
        "pinned->push_back(std::move(res));"
    )


def test_native_event_sync_disarms_only_after_both_checks_succeed():
    source = _native_source()
    signature = re.search(
        r"static void SynchronizeWithEvent\(\s*cudaStream_t stream,\s*"
        r"worker_detail::ScopedCudaEvent& event,\s*"
        r"worker_detail::CopyStreamDrainGuard& drain_guard\)\s*\{", source,
    )
    assert signature is not None
    body = _braced_body(source, signature.end() - 1)
    assert "ScopedCudaEvent" not in body  # creation belongs before enqueue
    assert re.fullmatch(
        r"\s*CUDA_CHECK\(cudaEventRecord\(event.get\(\), stream\)\);\s*"
        r"CUDA_CHECK\(cudaEventSynchronize\(event.get\(\)\)\);\s*"
        r"drain_guard.disarm\(\);\s*", body,
    )


def test_native_host_mapping_and_registration_share_the_copy_lifetime():
    source = _native_source()
    assert source.count("host_mapping = pinned_mapping_") == 6
    assert source.count("drain_guard.track(host_mapping);") == 6
    assert source.count("backend_owner = backend_owner_") == 6
    assert source.count("drain_guard.track(backend_owner);") == 6
    assert "geometry_.Reset(backend_.config());" in source
    mapping = re.search(r"struct PinnedHostMapping\s*\{", source)
    assert mapping is not None
    body = _braced_body(source, mapping.end() - 1)
    assert "std::shared_ptr<HostPagedKVBackend> backend;" in body
    assert "UnregisterPinnedRange(segments.back(), device_index, logger);" in body
    assert body.index("UnregisterPinnedRange(") < body.index("segments.pop_back();")
    assert "RetainUndrainedCopyResources({backend});" in body
    unregister = re.search(r"void UnregisterPinnedMemory\(\)\s*\{", source)
    assert unregister is not None
    body = _braced_body(source, unregister.end() - 1)
    assert "if (pinned_mapping_ && pinned_mapping_.use_count() == 1)" in body
    assert body.index("pinned_mapping_->Unregister();") < body.index("pinned_mapping_.reset();")
    assert "pinned_mapping_.reset();" in body
    assert "UnregisterPinnedRange(" not in body


def _extract_cpp_definition(source, marker):
    """Keep the production definition verbatim, including templates and strings."""
    start = source.index(marker)
    masked = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"',
                    lambda match: " " * len(match[0]), source, flags=re.S)
    brace = masked.index("{", start)
    end = brace + len(_braced_body(masked, brace)) + 2
    if source[end:end + 1] == ";":
        end += 1
    return source[start:end] + "\n"


def _native_lifecycle_harness():
    source = NATIVE_HEADER.read_text()
    backend = NATIVE_HEADER.with_name("host_paged_kv_backend.h").read_text()
    layout = NATIVE_HEADER.with_name("host_paged_kv_layout.h").read_text()
    geometry = NATIVE_HEADER.with_name("host_paged_kv_geometry.h").read_text()
    def extract(marker):
        return _extract_cpp_definition(source, marker)

    # Only platform services are doubles. The lifetime guards, layout, geometry,
    # shutdown methods, copy helpers and all six copy lambdas are real source.
    result = CPP_PLATFORM_DOUBLES
    result += "using LayerMapping = std::vector<std::int32_t>;\n"
    for marker in ("enum class HostKVPageFormat", "inline std::string ToString(",
                   "struct HostPagedKVConfig", "inline std::uint64_t HashCombine("):
        result += _extract_cpp_definition(backend, marker)
    result += r"""
constexpr std::size_t kHostKVScaleBytesPerToken = 4;
namespace detail {
HostPagedKVConfig SanitizeConfig(HostPagedKVConfig config) { return config; }
std::size_t AlignUp(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }
}
std::uint64_t HashHostKVConfig(const HostPagedKVConfig&) { return 0; }
"""
    result += layout[layout.index("enum class HostKVMode"):
                     layout.index("}  // namespace batchgen::kv")]
    result += _extract_cpp_definition(geometry, "class HostPagedKVGeometry")
    result += CPP_BACKEND_DOUBLE
    result += "namespace worker_detail {\n"
    result += r"""
void UnregisterPinnedRange(void* base, int, const std::shared_ptr<spdlog::logger>&) {
    CUDA_CHECK(cudaHostUnregister(base));
}
void LaunchUvaPageCopyKernel(uint8_t** src, uint8_t** dst, std::size_t bytes,
                           int count, cudaStream_t stream,
                           const std::int64_t* sizes = nullptr) {
    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst[i], src[i], sizes ? sizes[i] : bytes,
                                  cudaMemcpyDeviceToHost, stream));
    }
}
"""
    for marker in ("inline void RetainUndrainedCopyResources(",
                   "struct CopyStreamDrainGuard", "struct PinnedHostMapping",
                   "class ScopedCudaEvent"):
        result += extract(marker)
    result += "}\n" + extract("struct KVAsyncTask")
    result += "using SequenceLengthMap = std::unordered_map<std::int64_t, std::size_t>;\n"
    result += "using SequenceLengthVector = std::vector<std::size_t>;\n"
    result += "using SequenceLengths = std::variant<SequenceLengthMap, SequenceLengthVector>;\n"
    result += CPP_VIEW_DOUBLE
    for marker in (
        "~HostPagedKVWorkerView()", "void Shutdown()", "void UnregisterPinnedMemory()",
        "void ResetCopyStreams()", "enum class CopyDirection",
        "at::cuda::CUDAStream CopyStreamHandle(", "void EnsureNotShutDown(",
        "static constexpr cudaMemcpyKind ToCudaMemcpyKind(", "static void EnqueueCopy(",
        "struct PageLocation", "struct DevicePointerBatch", "struct PageCopyPlan",
        "struct CopyPointerPair {", "struct CopyPointerPairHash",
        "static void LaunchPlanFromPinned(", "static PageLocation ResolvePageLocation(",
        "static std::size_t ResolveSequenceLength(",
        "static void EnsureSequenceLengthsVectorIndex(",
        "static void EnsureLengthWithinTensorCapacity(",
        "template <typename Map>\n    static auto RequireSequenceLengthIterator(",
        "template <typename HostPtrProvider>\n    static PageCopyPlan BuildPageCopyPlan(",
        "template <typename Fn>\n    static void ForEachPageChunk(",
        "template <typename Fn>\n    KVAsyncTask LaunchAsyncTask(",
        "static void SynchronizeWithEvent(",
        "std::shared_ptr<worker_detail::ScopedCudaEvent> RecordProducerEvent()",
        "static void WaitForProducerEvent(",
    ):
        result += extract(marker)
    copies = [span for _, body, span in _async_lambdas(_native_source())
              if "CopyStreamDrainGuard" in body]
    assert len(copies) == 6
    for i, (start, end) in enumerate(copies):
        result += f"KVAsyncTask Copy{i}() {{\n" + CPP_COPY_INPUTS
        result += source[start:end] + ");\n}\n"
    result += "};\n"
    # Instantiate both V-cache branches, including the real nested callbacks.
    result += "template struct HostPagedKVWorkerView<HostKVMode::kMHA>;\n"
    result += "template struct HostPagedKVWorkerView<HostKVMode::kMLA>;\n"
    result += CPP_LIFECYCLE_TESTS
    return result


CPP_PLATFORM_DOUBLES = r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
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
using cudaStream_t = int;
using cudaEvent_t = int*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0, cudaErrorLaunchFailure = 4;
constexpr unsigned int cudaEventDisableTiming = 2;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
std::atomic<int> sync_status{cudaSuccess}, sync_calls{0}, unregister_calls{0};
std::atomic<int> unregister_status{cudaSuccess}, backend_live{0}, copy_calls{0};
std::atomic<int> record_status{cudaSuccess}, event_sync_status{cudaSuccess};
std::atomic<std::int64_t> last_backend_value{0};
std::promise<void>* task_entered = nullptr;
std::shared_future<void> task_resume;
std::thread::id issuing_thread;
#define CUDA_CHECK(expr) do { if ((expr) != cudaSuccess) \
    throw std::runtime_error(#expr); } while (false)
cudaError_t cudaStreamSynchronize(cudaStream_t) { ++sync_calls; return sync_status; }
cudaError_t cudaHostUnregister(void*) {
    assert(backend_live > 0);
    ++unregister_calls;
    return unregister_status;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
    *event = new int(0); return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) { delete event; return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "test error"; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return record_status; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return event_sync_status; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) {
    if (task_entered) {
        assert(std::this_thread::get_id() != issuing_thread);
        task_entered->set_value();
        task_resume.get();
    }
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                           cudaMemcpyKind, cudaStream_t stream) {
    assert(stream == 1 && backend_live > 0);
    std::memcpy(dst, src, bytes);
    ++copy_calls;
    return cudaSuccess;
}
namespace spdlog {
struct logger {
    template <typename... T> void error(const char*, T&&...) {}
    template <typename... T> void info(const char*, T&&...) {}
    template <typename... T> void debug(const char*, T&&...) {}
};
}
namespace at::cuda {
struct CUDAStream { cudaStream_t stream() const { return 1; } };
CUDAStream getCurrentCUDAStream(int) { return {}; }
}
namespace c10::cuda {
struct OptionalCUDAGuard {
    explicit OptionalCUDAGuard(int device) { assert(device == 0); }
    ~OptionalCUDAGuard() {}
};
}
namespace torch {
struct Tensor {
    std::shared_ptr<std::vector<std::int64_t>> data =
        std::make_shared<std::vector<std::int64_t>>(64, 0);
    template <typename T = void> T* data_ptr() const {
        return reinterpret_cast<T*>(data->data());
    }
    std::int64_t numel() const { return data->size(); }
};
}
"""

CPP_BACKEND_DOUBLE = r"""
struct HostPagedKVBackend {
    HostPagedKVConfig config_;
    std::vector<std::byte> bytes;
    HostPagedKVBackend(HostPagedKVConfig config, std::size_t size)
        : config_(std::move(config)), bytes(size, std::byte{0}) { ++backend_live; }
    ~HostPagedKVBackend() {
        std::int64_t value = 0;
        std::memcpy(&value, bytes.data() + 16, sizeof(value));
        last_backend_value = value;
        --backend_live;
    }
    const HostPagedKVConfig& config() const { return config_; }
    std::byte* DataBase() { return bytes.data(); }
};
HostPagedKVConfig MakeConfig() {
    HostPagedKVConfig config;
    config.num_layers = 1; config.num_pages = 2; config.page_size_tokens = 2;
    config.num_k_heads = 1; config.k_head_dim = 8; config.k_element_size_bytes = 1;
    config.num_v_heads = 1; config.v_head_dim = 8; config.v_element_size_bytes = 1;
    return config;
}
"""

CPP_VIEW_DOUBLE = r"""
template <HostKVMode Mode>
struct HostPagedKVWorkerView {
    using Layout = HostPagedKVLayout<Mode>;
    static constexpr bool kHasVCache = Layout::kHasVCache;
    static constexpr std::string_view kClassTag = "HostPagedKVWorkerView";
    HostPagedKVConfig config_ = MakeConfig();
    Layout layout_{config_};
    std::shared_ptr<HostPagedKVBackend> backend_owner_ =
        std::make_shared<HostPagedKVBackend>(config_, layout_.DataSectionBytes());
    HostPagedKVBackend& backend_ = *backend_owner_;
    HostPagedKVGeometry geometry_{config_};
    std::shared_ptr<spdlog::logger> logger_ = std::make_shared<spdlog::logger>();
    std::shared_ptr<worker_detail::PinnedHostMapping> pinned_mapping_ =
        std::make_shared<worker_detail::PinnedHostMapping>(backend_owner_, 0, logger_);
    bool pinned_registered_ = true, shutdown_ = false, copy_streams_ready_ = true;
    int device_index_ = 0;
    void* pinned_base_ = backend_.DataBase();
    std::size_t pinned_bytes_ = layout_.DataSectionBytes();
    std::optional<at::cuda::CUDAStream> h2d_stream_{std::in_place};
    std::optional<at::cuda::CUDAStream> d2h_stream_{std::in_place};
    struct PageTable {
        std::vector<std::vector<std::int32_t>> pages{{1}};
        void Clear() { pages.clear(); }
    } page_table_;
    inline static std::atomic<std::uint64_t> task_id_counter_{0};
    HostPagedKVWorkerView() {
        geometry_.Reset(backend_.config());
        pinned_mapping_->segments.push_back(pinned_base_);
    }
"""

CPP_COPY_INPUTS = r"""
    EnsureNotShutDown("test copy");
    [[maybe_unused]] constexpr std::string_view kOpName = "test copy";
    [[maybe_unused]] std::string op_name_text = "test copy", op_name_string = "test copy";
    [[maybe_unused]] std::size_t physical_layer_idx = 0, total_pages = 1, num_layers = 1;
    [[maybe_unused]] std::size_t pointer_columns = 1, copy_entries = 1;
    [[maybe_unused]] std::size_t tokens_per_sequence = 1, capacity = 1;
    [[maybe_unused]] std::vector<std::int64_t> sequence_ids{7};
    [[maybe_unused]] auto per_seq_pages = page_table_.pages, page_table = page_table_.pages;
    [[maybe_unused]] std::vector<std::size_t> packed_lengths{1}, sequence_offsets{0};
    [[maybe_unused]] SequenceLengths sequence_lengths = SequenceLengthVector{0};
    [[maybe_unused]] SequenceLengths raw_start_positions = SequenceLengthVector{0};
    [[maybe_unused]] SequenceLengths token_counts = SequenceLengthVector{1};
    [[maybe_unused]] torch::Tensor pointer_slots, prepared_k, flattened_k_ptrs;
    prepared_k.data_ptr<std::int64_t>()[0] = 42;
    [[maybe_unused]] std::optional<torch::Tensor> prepared_v, prepared_scales, flattened_v_ptrs;
    [[maybe_unused]] DevicePointerBatch batch;
    [[maybe_unused]] std::vector<torch::Tensor> entries;
    [[maybe_unused]] auto** src_host = reinterpret_cast<uint8_t**>(pointer_slots.data_ptr());
    [[maybe_unused]] auto** dst_host = src_host + capacity;
    [[maybe_unused]] auto* copy_sizes = pointer_slots.data_ptr<std::int64_t>() + 2 * capacity;
    [[maybe_unused]] auto producer_event = RecordProducerEvent();
"""

CPP_LIFECYCLE_TESTS = r"""
using View = HostPagedKVWorkerView<HostKVMode::kMHA>;
void TestShutdownDuringCopy(bool have_mapping) {
    auto view = std::make_unique<View>();
    std::weak_ptr<HostPagedKVBackend> backend = view->backend_owner_;
    if (!have_mapping) view->UnregisterPinnedMemory();
    std::weak_ptr<worker_detail::PinnedHostMapping> mapping = view->pinned_mapping_;
    const int unregister_before = unregister_calls;
    const int sync_before = sync_calls;
    const int copies_before = copy_calls;
    std::promise<void> entered, resume;
    task_entered = &entered;
    task_resume = resume.get_future().share();
    issuing_thread = std::this_thread::get_id();
    {
        // This is the REAL single-token append lambda, including value capture,
        // page addressing, producer wait, resource tracking and event completion.
        auto task = view->Copy2();
        assert(entered.get_future().wait_for(std::chrono::seconds(5)) ==
               std::future_status::ready);
        view->Shutdown();
        assert(view->shutdown_ && view->page_table_.pages.empty());
        bool rejected = false;
        try { view->Copy2(); } catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
        view.reset();
        assert(!backend.expired());
        assert(!have_mapping || !mapping.expired());
        assert(unregister_calls == unregister_before);
        resume.set_value();
        task.wait();
        assert(copy_calls == copies_before + 1);
        assert(sync_calls == sync_before);  // successful event path disarmed
        // std::async may keep the closure until its shared state is released.
    }
    task_entered = nullptr;
    task_resume = {};
    assert(backend.expired() && mapping.expired());
    assert(last_backend_value == 42);
    assert(unregister_calls == unregister_before + (have_mapping ? 1 : 0));
}
void TestDrainOnException(bool fail_drain, int failure) {
    std::weak_ptr<int> resource;
    std::weak_ptr<HostPagedKVBackend> backend;
    std::weak_ptr<worker_detail::PinnedHostMapping> mapping;
    const int sync_before = sync_calls;
    const int unregister_before = unregister_calls;
    sync_status = fail_drain ? cudaErrorLaunchFailure : cudaSuccess;
    auto task = std::async(std::launch::async, [&] {
        View view;
        auto held = std::make_shared<int>(17);
        resource = held; backend = view.backend_owner_; mapping = view.pinned_mapping_;
        worker_detail::ScopedCudaEvent event(view.logger_);
        worker_detail::CopyStreamDrainGuard guard(1);
        guard.track(view.backend_owner_);
        guard.track(view.pinned_mapping_);
        guard.track(held);
        held.reset();
        view.Shutdown();
        assert(!resource.expired() && !mapping.expired());
        guard.arm();
        if (failure == 0) throw std::runtime_error("mid-enqueue failure");
        record_status = failure == 1 ? cudaErrorLaunchFailure : cudaSuccess;
        event_sync_status = failure == 2 ? cudaErrorLaunchFailure : cudaSuccess;
        View::SynchronizeWithEvent(1, event, guard);
        assert(false);
    });
    bool threw = false;
    try { task.get(); } catch (const std::runtime_error&) { threw = true; }
    assert(threw && sync_calls == sync_before + 1);
    assert(resource.expired() == !fail_drain);
    assert(mapping.expired() == !fail_drain);
    assert(backend.expired() == !fail_drain);
    assert(unregister_calls == unregister_before + (fail_drain ? 0 : 1));
    sync_status = record_status = event_sync_status = cudaSuccess;
}
void TestExplicitUnregisterError() {
    View view;
    assert(view.pinned_mapping_.use_count() == 1);
    const int before = unregister_calls;
    unregister_status = cudaErrorLaunchFailure;
    bool threw = false;
    try { view.Shutdown(); } catch (const std::runtime_error&) { threw = true; }
    assert(threw && view.shutdown_ && unregister_calls == before + 1);
    assert(view.pinned_mapping_->segments.size() == 1);
    unregister_status = cudaSuccess;
    view.Shutdown();
    assert(!view.pinned_mapping_ && unregister_calls == before + 2);
}
int main() {
    static_assert(std::is_copy_constructible_v<View::Layout>);
    static_assert(std::is_copy_constructible_v<HostPagedKVGeometry>);
    TestShutdownDuringCopy(true);
    TestShutdownDuringCopy(false);  // backend_owner alone must protect host_base
    TestExplicitUnregisterError();
    assert(backend_live == 0);
    for (bool fail_drain : {false, true}) {
        for (int failure : {0, 1, 2}) TestDrainOnException(fail_drain, failure);
    }
    std::cout << "C++17 lifecycle runtime: all cases passed\n";
}
"""


def test_native_cpp17_lifecycle_runtime(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 lifecycle test requires a C++ compiler")
    source = tmp_path / "native_lifecycle.cpp"
    binary = tmp_path / "native_lifecycle"
    source.write_text(_native_lifecycle_harness())
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                    str(source), "-o", str(binary)], check=True, timeout=60)
    completed = subprocess.run([str(binary)], check=True, capture_output=True,
                               text=True, timeout=30)
    assert completed.stdout == "C++17 lifecycle runtime: all cases passed\n"
