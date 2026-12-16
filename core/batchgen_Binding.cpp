// clang-format off
/* ----------------------------------------------------------------------------  *
 *  BatchGen                                                                      *
 *  Copyright (c) 2025-2026 BatchGen Team                                            *
 *                                                                               *
 *  licensed under the apache license, version 2.0 (the "license");              *
 *  you may not use this file except in compliance with the license.             *
 *                                                                               *
 *  you may obtain a copy of the license at                                      *
 *                                                                               *
 *                  http://www.apache.org/licenses/license-2.0                   *
 *                                                                               *
 *  unless required by applicable law or agreed to in writing, software          *
 *  distributed under the license is distributed on an "as is" basis,            *
 *  without warranties or conditions of any kind, either express or implied.     *
 *  see the license for the specific language governing permissions and          *
 *  limitations under the license.                                               *
 * ---------------------------------------------------------------------------- */
// clang-format on

#include "GPU_Weight_Buffer/replica_control_block.h"
#include "KV_Storage/host_paged_kv_manager.h"
#include "KV_Storage/host_paged_kv_worker_view.h"
#include "KV_Storage/host_prefix_cache_coordinator.h"
#include "KV_Storage/compressed_state_host_manager.h"
#include "KV_Storage/compressed_ratio_host_paged_kv_worker_view.h"
#include "KV_Storage/swa_host_paged_kv_worker_view.h"
#include "batchgen.h"
#include "Parameter_Server/posix_shm.h"
#include "Weights_Storage/Weights_Storage.h"
#include "Weights_Storage/distributed_weight_daemon.h"
#include "allocator.h"
#include "data_structures.h"
#include <ATen/cuda/CachingHostAllocator.h>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;
namespace kv = batchgen::kv;

namespace {

template <typename T, typename = void>
struct HasCompressionRatio : std::false_type {};

template <typename T>
struct HasCompressionRatio<
    T, std::void_t<decltype(std::declval<const T&>().compression_ratio())>>
    : std::true_type {};

template <typename T, typename = void>
struct HasGrowSequencePages : std::false_type {};

template <typename T>
struct HasGrowSequencePages<
    T, std::void_t<decltype(std::declval<T&>().GrowSequencePages(
           std::declval<std::int64_t>(), std::declval<std::size_t>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct HasGrowPagesForSequences : std::false_type {};

template <typename T>
struct HasGrowPagesForSequences<
    T, std::void_t<decltype(std::declval<T&>().GrowPagesForSequences(
           std::declval<const std::vector<std::int64_t>&>(),
           std::declval<const std::vector<std::size_t>&>()))>>
    : std::true_type {};

template <typename T>
struct IsDirectHostPagedKVWorkerView : std::false_type {};

template <kv::HostKVMode Mode, typename Layout, typename LayerMapper>
struct IsDirectHostPagedKVWorkerView<
    kv::HostPagedKVWorkerView<Mode, Layout, LayerMapper>> : std::true_type {};

template <typename Manager>
void BindHostPagedManager(py::module& m, const char* name) {
    py::class_<Manager>(m, name)
        .def(py::init<EngineConfig, ModelConfig>())
        .def(py::init<kv::HostPagedKVConfig>())
        // Creating the region maps and populates the whole Host-KV budget,
        // tens of seconds for a large one; the server process's cluster
        // heartbeat thread must keep running meanwhile.
        .def("initialize", &Manager::Initialize, py::arg("create_region"),
             py::call_guard<py::gil_scoped_release>())
        .def("allocate_pages",
             [](Manager& self, std::int64_t sequence_id,
                std::size_t num_tokens) {
                 return self.AllocatePages(sequence_id, num_tokens);
             },
             py::arg("sequence_id"), py::arg("num_tokens"))
       .def("free_sequence", &Manager::FreeSequence,
           py::arg("sequence_id"))
       .def("free_sequences", &Manager::FreeSequences,
           py::arg("sequence_ids"))
        .def("release_all_sequences", &Manager::ReleaseAllSequences)
        .def("build_page_table", &Manager::BuildPageTable,
             py::arg("sequence_ids"))
        .def("get_stats", &Manager::GetStats)
        .def("get_audited_stats", &Manager::GetAuditedStats,
             "get_stats() plus a whole-region walk (sequence-table occupancy "
             "and the used-page identity) under both region locks. "
             "O(table + pages): for a periodic health line, never per step.")
        .def("memfd_fd", &Manager::memfd_fd)
       .def("__repr__",
           [](const Manager& self) { return self.DebugString(); })
        .def("get_sequence_layer_page_pointers",
             [](Manager& self, std::int64_t sequence_id,
                std::size_t layer_idx,
                std::optional<std::size_t> max_tokens) {
                 auto result = self.GetSequenceLayerPagePointers(
                     sequence_id, layer_idx, max_tokens);
                 py::list k_ptrs;
                 for (void* ptr : result.first) {
                     k_ptrs.append(py::int_(
                         reinterpret_cast<std::uintptr_t>(ptr)));
                 }
                 py::object v_ptrs = py::none();
                 if (result.second.has_value()) {
                     py::list v_list;
                     for (void* ptr : result.second.value()) {
                         v_list.append(py::int_(
                             reinterpret_cast<std::uintptr_t>(ptr)));
                     }
                     v_ptrs = std::move(v_list);
                 }
                 return py::make_tuple(std::move(k_ptrs), v_ptrs);
             },
             py::arg("sequence_id"), py::arg("layer_idx"),
             py::arg("max_tokens") = py::none());
}

template <typename WorkerView>
std::vector<typename WorkerView::BatchedKVEntry> ParseBatchedKVEntries(
    py::list entries_py) {
    std::vector<typename WorkerView::BatchedKVEntry> entries;
    entries.reserve(entries_py.size());
    for (auto item : entries_py) {
        auto tup = py::cast<py::tuple>(item);
        const auto fields = py::len(tup);
        if (fields != 3 && fields != 4) {
            throw std::invalid_argument(
                "async_append_decode_kv_to_host_batched_kernel entries must "
                "be (layer_idx, k_tensor, v_tensor|None) or "
                "(layer_idx, k_tensor, v_tensor|None, scale_tensor|None)");
        }
        typename WorkerView::BatchedKVEntry entry;
        entry.layer_idx = py::cast<std::size_t>(tup[0]);
        entry.k_tensor = py::cast<torch::Tensor>(tup[1]);
        if (!tup[2].is_none()) {
            entry.v_tensor = py::cast<torch::Tensor>(tup[2]);
        }
        if (fields == 4 && !tup[3].is_none()) {
            entry.scale_tensor = py::cast<torch::Tensor>(tup[3]);
        }
        entries.emplace_back(std::move(entry));
    }
    return entries;
}

template <typename Manager>
std::vector<typename Manager::BatchedStateEntry> ParseBatchedStateEntries(
    py::list entries_py) {
    std::vector<typename Manager::BatchedStateEntry> entries;
    entries.reserve(entries_py.size());
    for (auto item : entries_py) {
        auto tup = py::cast<py::tuple>(item);
        if (py::len(tup) != 2) {
            throw std::invalid_argument(
                "async_append_decode_state_to_host_batched_kernel entries "
                "must be (layer_idx, state_tensor)");
        }
        typename Manager::BatchedStateEntry entry;
        entry.layer_idx = py::cast<std::size_t>(tup[0]);
        entry.state_tensor = py::cast<torch::Tensor>(tup[1]);
        entries.emplace_back(std::move(entry));
    }
    return entries;
}

template <typename WorkerView>
void BindCommonHostPagedWorkerViewMethods(py::class_<WorkerView>& cls) {
    cls
        .def("initialize", &WorkerView::Initialize,
             py::arg("device_index"),
             py::arg("create_region") = false)
        .def("shutdown", &WorkerView::Shutdown)
        .def("data_base_address",
             [](WorkerView& self) -> std::uintptr_t {
                 return reinterpret_cast<std::uintptr_t>(self.DataBase());
             })
        .def("k_page_ptr",
             [](WorkerView& self, std::size_t layer_idx,
                std::int32_t page_idx) -> std::uintptr_t {
                 return reinterpret_cast<std::uintptr_t>(
                     self.KPagePtr(layer_idx, page_idx));
             },
             py::arg("layer_idx"), py::arg("page_idx"),
             "Return the host K page pointer. For mapped worker views, "
             "layer_idx is a logical layer id and is resolved to a physical "
             "layer id before address calculation. For normal worker views, "
             "logical and physical layer ids are identical.")
        .def(
            "v_page_ptr",
            [](WorkerView& self, std::size_t layer_idx,
               std::int32_t page_idx) -> std::uintptr_t {
                if constexpr (WorkerView::kHasVCache) {
                    return reinterpret_cast<std::uintptr_t>(
                        self.VPagePtr(layer_idx, page_idx));
                }
                throw std::runtime_error(
                    "V cache is disabled for this worker view");
            },
            py::arg("layer_idx"), py::arg("page_idx"),
            "Return the host V page pointer. For mapped worker views, "
            "layer_idx is a logical layer id and is resolved to a physical "
            "layer id before address calculation. Raises when this worker "
            "view has no V cache.")
        .def("get_stats", &WorkerView::GetStats)
        .def("get_audited_stats", &WorkerView::GetAuditedStats,
             "get_stats() plus a whole-region walk (sequence-table occupancy "
             "and the used-page identity) under both region locks. "
             "O(table + pages): for a periodic health line, never per step.")
       .def("build_page_table",
           [](WorkerView& self,
             const std::vector<std::int64_t>& sequence_ids) {
              return self.BuildPageTable(sequence_ids);
           },
           py::arg("sequence_ids"))
       .def("register_sequences", &WorkerView::RegisterSequences,
           py::arg("sequence_ids"))
       .def("set_sequence_pages", &WorkerView::SetSequencePages,
           py::arg("sequence_id"), py::arg("page_ids"),
           "Overwrite this view's LOCAL page table for one sequence without "
           "touching the shared backend allocator. Used by the G>1 host-KV "
           "mirror: the serve-group leader owns the shared region, the other "
           "ranks of its group install the page table it produced.")
       .def("unregister_sequence", &WorkerView::UnregisterSequence,
           py::arg("sequence_id"))
       .def("unregister_sequences", &WorkerView::UnregisterSequences,
           py::arg("sequence_ids"))
       .def("release_sequence_pages", &WorkerView::ReleaseSequencePages,
            py::arg("sequence_ids"))
       .def("read_sequence_kv_to_cpu", &WorkerView::ReadSequenceKVToCPU,
            py::arg("sequence_id"),
            "Read all KV pages for a sequence directly to CPU tensors (no GPU). "
            "Returns (k_tensor, v_tensor). For MLA, v_tensor is empty. "
            "The returned tensor's first dimension is physical layer id; this "
            "method does not expand or reorder logical layer ids for mapped "
            "worker views.")
       .def("write_sequence_kv_from_cpu", &WorkerView::WriteSequenceKVFromCPU,
            py::arg("sequence_id"), py::arg("k_tensor"),
            py::arg("v_tensor") = std::nullopt,
            "Write KV data from CPU tensors directly to host pages (no GPU). "
            "The input tensor's first dimension is physical layer id; this "
            "method does not accept logical layer ids for mapped worker views.")
       .def("async_offload_layer_kv_to_host",
           &WorkerView::AsyncOffloadLayerKVToHost,
           py::arg("layer_idx"), py::arg("sequence_ids"),
           py::arg("k_tensor"), py::arg("v_tensor") = py::none(),
           py::arg("sequence_lengths"),
           py::arg("scale_tensor") = py::none(),
           "Offload one layer of prefill KV into host pages. For mapped "
           "worker views, layer_idx is a logical layer id and is resolved to "
           "a physical layer id before writing. scale_tensor carries the "
           "fp32 per-token scales and is required by, and only accepted by, "
           "a page_split_fp8_scale region.")
       .def("async_append_decode_kv_to_host",
           &WorkerView::AsyncAppendDecodeKVToHost,
           py::arg("layer_idx"), py::arg("sequence_ids"),
           py::arg("k_tensor"), py::arg("v_tensor") = py::none(),
           py::arg("sequence_lengths"),
           py::arg("scale_tensor") = py::none(),
           "Append one decode token per sequence into host pages. For mapped "
           "worker views, layer_idx is a logical layer id and is resolved to "
           "a physical layer id before writing. scale_tensor carries the "
           "fp32 per-token scales and is required by, and only accepted by, "
           "a page_split_fp8_scale region.")
       .def("async_append_decode_kv_to_host_batched_kernel",
           [](WorkerView& self,
              py::list entries_py,
              std::vector<std::int64_t> sequence_ids,
              batchgen::kv::SequenceLengths sequence_lengths) {
               auto entries = ParseBatchedKVEntries<WorkerView>(entries_py);
               return self.AsyncAppendDecodeKVToHostBatchedKernel(
                   std::move(entries), std::move(sequence_ids),
                   std::move(sequence_lengths));
           },
           py::arg("entries"), py::arg("sequence_ids"),
           py::arg("sequence_lengths"),
           "Batched variant: all (layer × seq) host-KV writes issued by "
           "one UVA kernel launch on the DtoH stream. Replaces the "
           "per-layer async_append_decode_kv_to_host loop of 78×bsz "
           "cudaMemcpyAsync with 1 kernel reading pinned pointer arrays. Each "
           "entry's layer_idx is a logical layer id for mapped worker views "
           "and is resolved before building destination pointers. An entry "
           "may be (layer_idx, k_tensor, v_tensor|None) or, for a "
           "page_split_fp8_scale region, (layer_idx, k_tensor, v_tensor|None, "
           "scale_tensor); all data and scales share one kernel launch.")
       .def("async_append_decode_kv_to_host_variable_count_batched_kernel",
           [](WorkerView& self, py::list entries_py,
              std::vector<std::int64_t> sequence_ids,
              std::vector<std::int64_t> raw_start_positions,
              std::vector<std::int64_t> token_counts) {
               auto entries = ParseBatchedKVEntries<WorkerView>(entries_py);
               return self.AsyncAppendDecodeKVToHostVariableCountBatchedKernel(
                   std::move(entries), std::move(sequence_ids),
                   std::move(raw_start_positions), std::move(token_counts));
           },
           py::arg("entries"), py::arg("sequence_ids"),
           py::arg("raw_start_positions"), py::arg("token_counts"),
           "Append each row's accepted prefix from [B, S, H, D] tensors. "
           "Counts must be in [0, S]; zero rows need no pages. Entries accept "
           "the same optional FP32 scales as single-token append. All page "
           "chunks, layers, K/V and scales share one UVA kernel launch.")
        .def(
            "async_load_layer_kv_to_device",
            [](WorkerView& self, torch::Tensor sequence_ids,
               torch::Tensor k_device_ptrs,
               std::optional<torch::Tensor> v_device_ptrs) {
                return self.AsyncLoadLayerKVToDevice(
                    std::move(sequence_ids), std::move(k_device_ptrs),
                    std::move(v_device_ptrs));
            },
            py::arg("sequence_ids"), py::arg("k_device_ptrs"),
            py::arg("v_device_ptrs") = py::none(),
            "Schedule host-paged KV pages to be loaded onto device memory "
            "using pre-allocated GPU destinations. This loads all physical "
            "layers; destination pointer tensors are indexed by physical "
            "layer id even for mapped worker views.")
        .def(
            "async_load_layer_paged_kv_to_device",
            [](WorkerView& self, torch::Tensor sequence_ids,
               torch::Tensor active_page_counts,
               torch::Tensor k_device_ptrs,
               std::optional<torch::Tensor> v_device_ptrs) {
                return self.AsyncLoadLayerPagedKVToDevice(
                    std::move(sequence_ids), std::move(active_page_counts),
                    std::move(k_device_ptrs), std::move(v_device_ptrs));
            },
            py::arg("sequence_ids"), py::arg("active_page_counts"),
            py::arg("k_device_ptrs"),
            py::arg("v_device_ptrs") = py::none(),
            "Load only the active per-sequence KV pages using padded page "
            "tables. This loads all physical layers; destination pointer "
            "tensors are indexed by physical layer id even for mapped worker "
            "views.")
        .def("__repr__",
             [](const WorkerView& self) { return self.DebugString(); })
        .def(
            "allocate_pages_for_sequences",
            [](WorkerView& self,
               const std::vector<std::pair<std::int64_t, std::size_t>>&
                   requests) {
                std::vector<std::int64_t> sequence_ids;
                std::vector<std::size_t> num_tokens;
                sequence_ids.reserve(requests.size());
                num_tokens.reserve(requests.size());
                for (const auto& request : requests) {
                    sequence_ids.push_back(request.first);
                    num_tokens.push_back(request.second);
                }
                return self.AllocatePagesForSequences(sequence_ids,
                                                      num_tokens);
            })
        .def_property_readonly("device_index", &WorkerView::device_index)
        .def_property_readonly(
            "page_format",
            [](const WorkerView& self) {
                return self.config().page_format;
            },
            "Arrangement of one K page in THIS region (the config the region "
            "was created with), so a caller reads the format off the region "
            "instead of re-deriving it from a model profile.")
        .def_property_readonly(
            "is_page_split",
            [](const WorkerView& self) {
                return self.config().page_format ==
                       kv::HostKVPageFormat::kPageSplitFp8Scale;
            },
            "True when this region stores pages as [e4m3 K bytes][fp32 "
            "scales], i.e. every write must carry its per-token scales.")
        .def_property_readonly_static(
            "has_v_cache",
            [](py::object /* cls */) { return WorkerView::kHasVCache; })
        .def_property_readonly_static(
            "uses_logical_layer_mapping",
            [](py::object /* cls */) {
                return WorkerView::kUsesLogicalLayerMapping;
            })
        .def("resolve_physical_layer",
             [](WorkerView& self, std::size_t layer_idx) {
                 return self.ResolvePhysicalLayer(layer_idx,
                                                  "resolve_physical_layer");
             },
             py::arg("layer_idx"),
             "Resolve a logical layer id to the physical layer id used by "
             "this worker view. Normal worker views return layer_idx unchanged.")
        .def("get_sequence_layer_page_pointers",
             [](WorkerView& self, std::int64_t sequence_id,
                std::size_t layer_idx,
                std::optional<std::size_t> max_tokens) {
                 auto result = self.GetSequenceLayerPagePointers(
                     sequence_id, layer_idx, max_tokens);
                 py::list k_ptrs;
                 for (void* ptr : result.first) {
                     k_ptrs.append(py::int_(
                         reinterpret_cast<std::uintptr_t>(ptr)));
                 }
                 py::object v_ptrs = py::none();
                 if (result.second.has_value()) {
                     py::list v_list;
                     for (void* ptr : result.second.value()) {
                         v_list.append(py::int_(
                             reinterpret_cast<std::uintptr_t>(ptr)));
                     }
                     v_ptrs = std::move(v_list);
                 }
                 return py::make_tuple(std::move(k_ptrs), v_ptrs);
             },
             py::arg("sequence_id"), py::arg("layer_idx"),
             py::arg("max_tokens") = py::none(),
             "Return per-page K/V host pointers for one sequence and one "
             "layer. For mapped worker views, layer_idx is a logical layer id "
             "and is resolved to a physical layer id before address "
             "calculation.");

    if constexpr (HasGrowSequencePages<WorkerView>::value) {
        cls.def("grow_sequence_pages",
                [](WorkerView& self, std::int64_t sequence_id,
                   std::size_t num_pages) {
                    return self.GrowSequencePages(sequence_id, num_pages);
                },
                py::arg("sequence_id"), py::arg("num_pages"));
    }
    if constexpr (HasGrowPagesForSequences<WorkerView>::value) {
        cls.def(
            "grow_pages_for_sequences",
            [](WorkerView& self,
               const std::vector<std::pair<std::int64_t, std::size_t>>&
                   requests) {
                std::vector<std::int64_t> sequence_ids;
                std::vector<std::size_t> page_counts;
                sequence_ids.reserve(requests.size());
                page_counts.reserve(requests.size());
                for (const auto& request : requests) {
                    sequence_ids.push_back(request.first);
                    page_counts.push_back(request.second);
                }
                return self.GrowPagesForSequences(sequence_ids, page_counts);
            });
    }
    if constexpr (HasCompressionRatio<WorkerView>::value) {
        cls.def_property_readonly("compression_ratio",
                                  &WorkerView::compression_ratio);
    }
    if constexpr (IsDirectHostPagedKVWorkerView<WorkerView>::value) {
        cls.def("async_offload_packed_layer_kv_to_host",
                &WorkerView::AsyncOffloadPackedLayerKVToHost,
                py::arg("layer_idx"), py::arg("sequence_ids"),
                py::arg("k_tensor"), py::arg("v_tensor") = py::none(),
                py::arg("sequence_lengths"),
                py::arg("scale_tensor") = py::none(),
                "Offload one packed, variable-length prefill layer with one "
                "async task. K/V tensors use [sum(sequence_lengths), H, D] "
                "layout. For mapped worker views, layer_idx is resolved "
                "before writing. scale_tensor holds the fp32 per-token "
                "scales ([sum(sequence_lengths)]) and is required by, and "
                "only accepted by, a page_split_fp8_scale region.");
    }
}

template <typename WorkerView>
void BindPrefixHostPagedWorkerViewMethods(py::class_<WorkerView>& cls) {
    cls.def("async_offload_layer_kv_range_to_host",
            &WorkerView::AsyncOffloadLayerKVRangeToHost,
            py::arg("layer_idx"), py::arg("sequence_ids"),
            py::arg("k_tensor"), py::arg("v_tensor") = py::none(),
            py::arg("raw_start_positions"), py::arg("token_counts"),
            py::arg("scale_tensor") = py::none(),
            "Offload one layer of KV into a raw token range in host pages. "
            "scale_tensor holds the fp32 per-token scales ([B, S]) and is "
            "required by, and only accepted by, a page_split_fp8_scale "
            "region.")
        .def("attach_shared_prefix_pages",
            &WorkerView::AttachSharedPrefixPages,
            py::arg("sequence_id"), py::arg("page_ids"),
            "Prepend shared prefix Host page ids to a registered sequence's "
            "logical page table. Ownership remains with the prefix cache.")
        .def("attach_shared_prefix_pages_for_sequences",
             &WorkerView::AttachSharedPrefixPagesForSequences,
             py::arg("sequence_ids"), py::arg("page_ids_by_sequence"),
             "Prepend shared prefix Host pages for multiple registered "
             "sequences.")
        .def("retain_sequence_pages", &WorkerView::RetainSequencePages,
             py::arg("sequence_id"), py::arg("page_ids"),
             "Move exact sequence-owned pages into prefix-cache resident "
             "ownership without changing the worker logical page table.")
        .def("release_resident_pages", &WorkerView::ReleaseResidentPages,
             py::arg("page_ids"),
             "Release prefix-cache resident pages returned by coordinator "
             "eviction.")
        .def(
            "async_load_prefix_pages_to_device",
            [](WorkerView& self, torch::Tensor host_page_ids,
               torch::Tensor active_page_counts,
               torch::Tensor k_device_ptrs,
               std::optional<torch::Tensor> v_device_ptrs) {
                return self.AsyncLoadPrefixPagesToDevice(
                    std::move(host_page_ids), std::move(active_page_counts),
                    std::move(k_device_ptrs), std::move(v_device_ptrs));
            },
            py::arg("host_page_ids"), py::arg("active_page_counts"),
            py::arg("k_device_ptrs"),
            py::arg("v_device_ptrs") = py::none(),
            "Load prefix-cache Host page ids into pre-allocated GPU pages. "
            "Unlike async_load_layer_paged_kv_to_device, this reads directly "
            "from the provided physical Host page ids instead of resolving "
            "pages through sequence ids.");
}

template <typename WorkerView>
void BindHostPagedWorkerView(py::module& m, const char* name) {
    auto cls = py::class_<WorkerView>(m, name);
    cls.def(py::init<EngineConfig, ModelConfig>())
        .def(py::init<kv::HostPagedKVConfig>(), py::arg("config"));
    BindCommonHostPagedWorkerViewMethods(cls);
    BindPrefixHostPagedWorkerViewMethods(cls);
}

template <typename WorkerView>
void BindSWAHostPagedWorkerView(py::module& m, const char* name) {
    auto cls = py::class_<WorkerView>(m, name);
    cls.def(py::init<EngineConfig, ModelConfig, std::size_t>(),
            py::arg("engine_config"), py::arg("model_config"),
            py::arg("window_size_tokens"))
        .def(py::init<kv::HostPagedKVConfig, std::size_t>(),
             py::arg("config"), py::arg("window_size_tokens"));
    BindCommonHostPagedWorkerViewMethods(cls);
    cls
        .def_property_readonly("page_size_tokens",
                               &WorkerView::page_size_tokens)
        .def_property_readonly("window_size_tokens",
                               &WorkerView::window_size_tokens)
        .def_property_readonly("window_pages", &WorkerView::window_pages);
}

template <typename Manager>
void BindCompressedStateHostManager(py::module& m, const char* name) {
    py::class_<Manager>(m, name)
        .def(py::init<kv::CompressedStateHostConfig>(), py::arg("config"))
        .def("initialize", &Manager::Initialize, py::arg("device_index"))
        .def("shutdown", &Manager::Shutdown)
        .def("allocate_state_item", &Manager::AllocateStateItem,
             py::arg("sequence_id"))
        .def("allocate_state_items_for_sequences",
             &Manager::AllocateStateItemsForSequences,
             py::arg("sequence_ids"))
        .def("release_sequence_states", &Manager::ReleaseSequenceStates,
             py::arg("sequence_ids"))
        .def("async_offload_decode_state_to_host",
             &Manager::AsyncOffloadDecodeStateToHost, py::arg("layer_idx"),
             py::arg("sequence_ids"), py::arg("state_tensor"),
             py::arg("raw_positions"))
        .def("async_load_decode_state_to_device",
             &Manager::AsyncLoadDecodeStateToDevice, py::arg("layer_idx"),
             py::arg("sequence_ids"), py::arg("state_tensor"),
             py::arg("raw_positions"))
        .def("async_append_decode_state_to_host_batched_kernel",
             [](Manager& self, py::list entries_py,
                std::vector<std::int64_t> sequence_ids,
                batchgen::kv::SequenceLengths raw_positions) {
                 auto entries = ParseBatchedStateEntries<Manager>(entries_py);
                 return self.AsyncAppendDecodeStateToHostBatchedKernel(
                     std::move(entries), std::move(sequence_ids),
                     std::move(raw_positions));
             },
             py::arg("entries"), py::arg("sequence_ids"),
             py::arg("raw_positions"))
        .def("async_offload_state_items_to_host",
             &Manager::AsyncOffloadStateItemsToHost, py::arg("sequence_ids"),
             py::arg("state_device_ptrs"))
        .def("async_load_state_items_to_device",
             &Manager::AsyncLoadStateItemsToDevice, py::arg("sequence_ids"),
             py::arg("state_device_ptrs"))
        .def("get_sequence_layer_state_item_pointer",
             &Manager::GetSequenceLayerStateItemPointer,
             py::arg("sequence_id"), py::arg("layer_idx"))
        .def("state_item_ptr", &Manager::StateItemPtr,
             py::arg("layer_idx"), py::arg("state_item_id"))
        .def("resolve_state_slot", &Manager::ResolveStateSlot,
             py::arg("sequence_id"), py::arg("raw_position"))
        .def("resolve_physical_layer",
             [](const Manager& self, std::size_t layer_idx) {
                 return self.ResolvePhysicalLayer(layer_idx,
                                                  "resolve_physical_layer");
             },
             py::arg("layer_idx"))
        .def("get_stats", &Manager::GetStats)
        .def_property_readonly("device_index", &Manager::device_index)
        .def_property_readonly("ratio", &Manager::ratio)
        .def_property_readonly("overlap", &Manager::overlap)
        .def_property_readonly("num_state_items",
                               &Manager::num_state_items)
        .def_property_readonly("ring_size", &Manager::ring_size)
        .def_property_readonly("state_token_bytes",
                               &Manager::state_token_bytes)
        .def_property_readonly("state_item_bytes",
                               &Manager::state_item_bytes)
        .def_property_readonly("state_item_stride_bytes",
                               &Manager::state_item_stride_bytes)
        .def_property_readonly("layer_stride_bytes",
                               &Manager::layer_stride_bytes)
        .def_property_readonly("data_base_address",
                               &Manager::DataBaseAddress)
        .def("__repr__",
             [](const Manager& self) { return self.DebugString(); });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Cohort replica control block helpers: python owns the shared host
    // mapping (a node memfd tensor); rank 0 initializes the header once and
    // the engine attaches at plan install.
    m.def("replica_control_block_bytes",
          [](int64_t members, int64_t records_per_frame, int64_t num_types) {
              return static_cast<int64_t>(ReplicaControlBlock::bytes_required(
                  static_cast<size_t>(members),
                  static_cast<size_t>(records_per_frame),
                  static_cast<size_t>(num_types)));
          });
    m.def("replica_control_block_initialize",
          [](torch::Tensor mapping, int64_t members,
             int64_t records_per_frame, int64_t num_types) {
              ReplicaControlBlock::initialize(
                  mapping.data_ptr(), static_cast<size_t>(mapping.nbytes()),
                  static_cast<size_t>(members),
                  static_cast<size_t>(records_per_frame),
                  static_cast<size_t>(num_types));
          });
    py::class_<BatchGen>(m, "batchgen")
        .def(py::init<py::object, py::object, Weights_Storage&>())
        .def("Init", &BatchGen::Init)
        .def("terminate", &BatchGen::Terminate)
        // .def("set_batching_plan", &BatchGen::set_batching_plan)
        .def("kv_offload", &BatchGen::kv_offload)
        // .def("add_weight_storage", &BatchGen::add_weight_storage)
        // Streamed-SP8 starts the next layer's blocking host-weight acquire
        // from a Python prefetch thread.  Release the interpreter lock while
        // get_weights waits for the daemon/ring so the main thread can run
        // attention and MoE compute concurrently.
        .def("get_weights", &BatchGen::get_weights, py::arg("module_name"),
             py::call_guard<py::gil_scoped_release>())
        .def("free_weights_buffer", &BatchGen::free_weights_buffer)
        .def("free_weights_buffer_async",
             &BatchGen::free_weights_buffer_async)
        .def("free_weights_buffers_async",
             &BatchGen::free_weights_buffers_async)
        .def("attn", &BatchGen::attn)
        .def("submit_to_KV_queue", &BatchGen::submit_to_KV_queue)
        // .def("get_skeleton_state_dict", &BatchGen::get_skeleton_state_dict)
        .def("prefill_complete_sync", &BatchGen::prefill_complete_sync)
        .def("set_phase", &BatchGen::set_phase)
        .def("clear_kv_storage", &BatchGen::clear_kv_storage)
        .def("clear_kv_copy_queue", &BatchGen::clear_kv_copy_queue)
        .def("install_replica_plan", &BatchGen::install_replica_plan)
        .def("ring_segment_export_fd", &BatchGen::ring_segment_export_fd)
        .def("uninstall_replica_plan", &BatchGen::uninstall_replica_plan)
        .def("replica_cross_enable", &BatchGen::replica_cross_enable)
        .def("replica_cross_wait_staged",
             &BatchGen::replica_cross_wait_staged,
             py::call_guard<py::gil_scoped_release>())
        .def("replica_cross_slot_views", &BatchGen::replica_cross_slot_views)
        .def("replica_cross_complete", &BatchGen::replica_cross_complete,
             py::call_guard<py::gil_scoped_release>())
        .def("replica_cross_source_done",
             &BatchGen::replica_cross_source_done,
             py::call_guard<py::gil_scoped_release>())
        .def("replica_cross_frame_done", &BatchGen::replica_cross_frame_done,
             py::call_guard<py::gil_scoped_release>())
        .def("ring_segments", &BatchGen::ring_segments)
        .def("ring_field_layout", &BatchGen::ring_field_layout)
        .def("clear_kv_buffer", &BatchGen::clear_kv_buffer)
        .def("reset_prefill_buffer", &BatchGen::reset_prefill_buffer)
        .def("create_fake_kv_storage", &BatchGen::create_fake_kv_storage)
        // .def("get_tensor", &BatchGen::get_tensor,py::return_value_policy::take_ownership)
        .def("get_tensor", &BatchGen::get_tensor)
        .def("start_h2d_worker", &BatchGen::start_h2d_worker)
        .def("save_compressed_kv", &BatchGen::save_compressed_kv)
        .def("set_weight_copy_queue", &BatchGen::set_weight_copy_queue)
        .def("reset_weight_stream_profile",
             &BatchGen::reset_weight_stream_profile)
        .def("get_weight_stream_profile",
             &BatchGen::get_weight_stream_profile)
        .def("skip_weight_modules", &BatchGen::skip_weight_modules,
             py::arg("module_names"))
        .def("weight_stream_status", &BatchGen::weight_stream_status)
        .def("begin_weight_pass", &BatchGen::begin_weight_pass,
             py::arg("produce_only") = false)
        // end_weight_pass releases the interpreter lock itself while it
        // waits, and takes it back to build its result.
        .def("end_weight_pass", &BatchGen::end_weight_pass,
             py::arg("pass_id"))
        .def("cancel_weight_pass", &BatchGen::cancel_weight_pass,
             py::arg("pass_id"))
        // abort_weight_passes releases the interpreter lock itself while it
        // synchronizes the device.
        .def("abort_weight_passes", &BatchGen::abort_weight_passes)
        .def("reset_decoding_buffer", &BatchGen::reset_decoding_buffer)
        .def("stop_h2d_worker", &BatchGen::stop_h2d_worker)
        .def("copy_kv_to_worker",
             &BatchGen::copy_kv_to_worker,
             "Copy KV to worker for the given query global index and context length.")
        .def("clear_kv_gpu_storage",
             &BatchGen::clear_gpu_kv_storage,
             "Clear the GPU KV storage.")
        .def("get_kv_scale",
             &BatchGen::get_kv_scale,
             "Get the quantization scale for KV storage.")
        .def("get_past_key_states",
                &BatchGen::get_past_key_states,
                "Get the past key states for the given query global indices and max sequence length.")
           .def("init_weight_storage", &BatchGen::init_weight_storage,
                py::arg("shm_name"),
                py::arg("tensor_meta_shm_name"),
                py::arg("byte_size"),
                py::arg("enable_hugetlbfs"),
                py::arg("enable_thp") = false,
                py::arg("memfd_creator_pid") = -1,
                py::arg("memfd_fd") = -1,
                py::arg("tensor_meta_memfd_fd") = -1)
           .def_property(
              "host_paged_kv_worker_view",
              &BatchGen::host_paged_kv_worker_view,
              &BatchGen::set_host_paged_kv_worker_view,
              "Reference to the bound HostPagedKVWorkerView instance.")
          .def_property(
              "gpu_paged_kv_manager",
              &BatchGen::gpu_paged_kv_manager,
              &BatchGen::set_gpu_paged_kv_manager,
              "Python GPU paged KV manager bound to this engine.");
    
    py::class_<Weights_Storage>(m, "Weights_Storage")
        // Updated Constructor Binding
        .def(py::init<int, const std::string&>(), py::arg("device_id"),
             py::arg("log_level")) 
        
        .def("Init", &Weights_Storage::Init,
            py::arg("shm_name"),
            py::arg("byte_size"),
            py::arg("module_weights_shm"),
            py::arg("enable_hugetlbfs") = false,
            py::arg("enable_thp") = false,
            py::arg("memfd_creator_pid") = -1,
            py::arg("memfd_fd") = -1,
            py::arg("tensor_meta_memfd_fd") = -1)
        .def("InitDistributed", &Weights_Storage::InitDistributed,
            py::arg("config_path"), py::arg("cohort_epoch"))
        .def("get_tensor", &Weights_Storage::get_tensor,
            py::arg("module_key"));

    py::class_<DistributedWeightDaemon>(m, "DistributedWeightDaemon")
        .def(py::init<const std::string&>(), py::arg("config_path"))
        .def("start", &DistributedWeightDaemon::Start)
        // Waits minutes for the cross-node bootstrap in the server process,
        // whose cluster heartbeat thread needs the GIL to keep beating.
        .def("wait_ready", &DistributedWeightDaemon::WaitReady,
             py::arg("timeout_seconds"),
             py::call_guard<py::gil_scoped_release>())
        .def("cohort_epoch", &DistributedWeightDaemon::CohortEpoch)
        .def("begin_cohort_swap", &DistributedWeightDaemon::BeginCohortSwap,
             py::call_guard<py::gil_scoped_release>())
        .def("finish_cohort_swap",
             &DistributedWeightDaemon::FinishCohortSwap,
             py::arg("timeout_seconds"),
             py::call_guard<py::gil_scoped_release>())
        // Polled every second by the worker monitor while the pool serves;
        // the GIL is released so even a brief mutex wait never stalls the
        // cluster heartbeat thread.
        .def("status", &DistributedWeightDaemon::Status,
             py::call_guard<py::gil_scoped_release>())
        .def("prepare_stop", &DistributedWeightDaemon::PrepareStop)
        .def("stop", &DistributedWeightDaemon::Stop);
    
    py::enum_<kv::HostKVPageFormat>(m, "HostKVPageFormat")
        .value("CONTIGUOUS_AOS", kv::HostKVPageFormat::kContiguousAoS,
               "Token-major records: token t owns "
               "[t * k_token_bytes, (t + 1) * k_token_bytes) of its page.")
        .value("PAGE_SPLIT_FP8_SCALE",
               kv::HostKVPageFormat::kPageSplitFp8Scale,
               "The SoA page deep_gemm.fp8_paged_mqa_logits reads: the "
               "page's e4m3 K bytes, then one fp32 scale per token. "
               "k_head_dim carries TOTAL bytes per token (data + scale).")
        .export_values();

    py::class_<kv::HostPagedKVConfig>(m, "HostPagedKVConfig")
        .def(py::init<>())
        .def_readwrite("shm_name", &kv::HostPagedKVConfig::shm_name)
        .def_readwrite("num_layers", &kv::HostPagedKVConfig::num_layers)
        .def_readwrite("num_pages", &kv::HostPagedKVConfig::num_pages)
        .def_readwrite("page_size_tokens",
                       &kv::HostPagedKVConfig::page_size_tokens)
        .def_readwrite("num_k_heads", &kv::HostPagedKVConfig::num_k_heads)
        .def_readwrite("k_head_dim", &kv::HostPagedKVConfig::k_head_dim)
        .def_readwrite("num_v_heads", &kv::HostPagedKVConfig::num_v_heads)
        .def_readwrite("v_head_dim", &kv::HostPagedKVConfig::v_head_dim)
        .def_readwrite("k_element_size_bytes",
                       &kv::HostPagedKVConfig::k_element_size_bytes)
        .def_readwrite("v_element_size_bytes",
                       &kv::HostPagedKVConfig::v_element_size_bytes)
        .def_readwrite("sequence_table_capacity",
                       &kv::HostPagedKVConfig::sequence_table_capacity)
        .def_readwrite("alignment_bytes",
                       &kv::HostPagedKVConfig::alignment_bytes)
        .def_readwrite("page_format", &kv::HostPagedKVConfig::page_format)
        .def_readwrite("enable_thp", &kv::HostPagedKVConfig::enable_thp)
        .def_readwrite("allowed_numa_nodes", &kv::HostPagedKVConfig::allowed_numa_nodes)
        .def_readwrite("memfd_creator_pid",
                       &kv::HostPagedKVConfig::memfd_creator_pid)
        .def_readwrite("memfd_fd", &kv::HostPagedKVConfig::memfd_fd)
        .def_readwrite("logical_to_physical_layer",
                       &kv::HostPagedKVConfig::logical_to_physical_layer)
        .def_readwrite("logger_name", &kv::HostPagedKVConfig::logger_name)
        .def_readwrite("log_level", &kv::HostPagedKVConfig::log_level)
        .def("__repr__",
             [](const kv::HostPagedKVConfig& self) {
                 return kv::ToString(self);
             });

    // Pure functions over a config: no device, no shared memory, no region.
    // They let a CPU test pin the page geometry and the config fingerprint
    // that decides whether an existing shm region may be reused.
    m.def(
        "describe_host_kv_page_geometry",
        [](const kv::HostPagedKVConfig& config) {
            py::dict out;
            if (config.num_v_heads == 0) {
                kv::HostPagedKVLayout<kv::HostKVMode::kMLA> layout(config);
                out["has_v_cache"] = false;
                out["k_page_bytes"] = layout.KPageBytes();
                out["k_data_token_bytes"] = layout.KDataTokenBytes();
                out["scale_token_bytes"] = layout.ScaleTokenBytes();
                out["scale_region_offset"] = layout.ScaleRegionOffset();
                out["layer_stride_bytes"] = layout.LayerStrideBytes();
                out["data_section_bytes"] = layout.DataSectionBytes();
                out["fingerprint"] = layout.Fingerprint();
                out["is_page_split"] = layout.IsPageSplit();
            } else {
                kv::HostPagedKVLayout<kv::HostKVMode::kMHA> layout(config);
                out["has_v_cache"] = true;
                out["k_page_bytes"] = layout.KPageBytes();
                out["v_page_bytes"] = layout.VPageBytes();
                out["k_data_token_bytes"] = layout.KDataTokenBytes();
                out["scale_token_bytes"] = layout.ScaleTokenBytes();
                out["scale_region_offset"] = layout.ScaleRegionOffset();
                out["layer_stride_bytes"] = layout.LayerStrideBytes();
                out["data_section_bytes"] = layout.DataSectionBytes();
                out["fingerprint"] = layout.Fingerprint();
                out["is_page_split"] = layout.IsPageSplit();
            }
            return out;
        },
        py::arg("config"),
        "Byte geometry of one host-KV page for this config: page bytes, the "
        "per-token data and scale bytes, the scale region's offset inside a "
        "page, the layer stride, the data-section size and the layout "
        "fingerprint. Raises for an invalid config (the same validation the "
        "worker view applies).");
    m.def(
        "host_kv_config_hash",
        [](const kv::HostPagedKVConfig& config) {
            return kv::HashHostKVConfig(config);
        },
        py::arg("config"),
        "Hash of the physical-layout fields of a host-KV config. An existing "
        "shared-memory region is only reusable by a config with the same "
        "hash, so the page format is part of it.");

    py::class_<kv::HostPagedKVSequenceAudit>(m, "HostPagedKVSequenceAudit")
        .def(py::init<>())
        .def_readwrite("live_entries",
                       &kv::HostPagedKVSequenceAudit::live_entries)
        .def_readwrite("tombstone_entries",
                       &kv::HostPagedKVSequenceAudit::tombstone_entries)
        .def_readwrite("empty_entries",
                       &kv::HostPagedKVSequenceAudit::empty_entries)
        .def_readwrite("live_sequence_pages",
                       &kv::HostPagedKVSequenceAudit::live_sequence_pages)
        .def_readwrite("prefix_resident_pages",
                       &kv::HostPagedKVSequenceAudit::prefix_resident_pages)
        .def_readwrite("page_identity_delta",
                       &kv::HostPagedKVSequenceAudit::page_identity_delta);

    py::class_<kv::HostPagedKVStats>(m, "HostPagedKVStats")
        .def(py::init<>())
        .def_readwrite("num_total_pages", &kv::HostPagedKVStats::num_total_pages)
        .def_readwrite("num_free_pages", &kv::HostPagedKVStats::num_free_pages)
        .def_readwrite("num_used_pages", &kv::HostPagedKVStats::num_used_pages)
        .def_readwrite("num_active_sequences",
                       &kv::HostPagedKVStats::num_active_sequences)
        .def_readwrite("sequence_table_capacity",
                       &kv::HostPagedKVStats::sequence_table_capacity)
        .def_readwrite("total_bytes", &kv::HostPagedKVStats::total_bytes)
        .def_readwrite("sequences_inserted",
                       &kv::HostPagedKVStats::sequences_inserted)
        .def_readwrite("sequences_released",
                       &kv::HostPagedKVStats::sequences_released)
        .def_readwrite("acquire_failures",
                       &kv::HostPagedKVStats::acquire_failures)
        // None unless the stats came from get_audited_stats().
        .def_readwrite("audit", &kv::HostPagedKVStats::audit)
        .def("__repr__",
             [](const kv::HostPagedKVStats& self) {
                 return kv::ToString(self);
             });

    py::enum_<kv::HostKVGroupSemantic>(m, "HostKVGroupSemantic")
        .value("FULL_KV", kv::HostKVGroupSemantic::kFullKV)
        .value("MLA_COMPRESSED_KV",
               kv::HostKVGroupSemantic::kMlaCompressedKV)
        .value("SWA_KV", kv::HostKVGroupSemantic::kSwaKV)
        .value("COMPRESSED_RATIO_KV",
               kv::HostKVGroupSemantic::kCompressedRatioKV);

    py::class_<kv::HostKVGroupSpec>(m, "HostKVGroupSpec")
        .def(py::init<>())
        .def_readwrite("group_id", &kv::HostKVGroupSpec::group_id)
        .def_readwrite("semantic", &kv::HostKVGroupSpec::semantic)
        .def_readwrite("required_for_reuse",
                       &kv::HostKVGroupSpec::required_for_reuse)
        .def_readwrite("raw_page_tokens",
                       &kv::HostKVGroupSpec::raw_page_tokens)
        .def_readwrite("compression_ratio",
                       &kv::HostKVGroupSpec::compression_ratio)
        .def("__repr__", [](const kv::HostKVGroupSpec& self) {
            return kv::ToString(self);
        });

    py::class_<kv::HostPageHandle>(m, "HostPageHandle")
        .def(py::init<>())
        .def_readwrite("page_id", &kv::HostPageHandle::page_id);

    py::class_<kv::GroupCommitPages>(m, "GroupCommitPages")
        .def(py::init<>())
        .def_readwrite("group_id", &kv::GroupCommitPages::group_id)
        .def_readwrite("pages", &kv::GroupCommitPages::pages);

    py::class_<kv::GroupPageRequirement>(m, "GroupPageRequirement")
        .def(py::init<>())
        .def_readwrite("group_id", &kv::GroupPageRequirement::group_id)
        .def_readwrite("min_pages", &kv::GroupPageRequirement::min_pages);

    py::class_<kv::GroupMaterializationSpan>(
        m, "GroupMaterializationSpan")
        .def_readonly("group_id", &kv::GroupMaterializationSpan::group_id)
        .def_readonly("raw_end_token",
                      &kv::GroupMaterializationSpan::raw_end_token)
        .def_readonly("pages", &kv::GroupMaterializationSpan::pages);

    py::class_<kv::PrefixLookupResult>(m, "PrefixLookupResult")
        .def_readonly("attachment_handle",
                      &kv::PrefixLookupResult::attachment_handle)
        .def_readonly("common_cached_tokens",
                      &kv::PrefixLookupResult::common_cached_tokens)
        .def_readonly("materialization_spans",
                      &kv::PrefixLookupResult::materialization_spans)
        .def_readonly("miss_reason_mask",
                      &kv::PrefixLookupResult::miss_reason_mask);

    py::class_<kv::PrefixCommitResult>(m, "PrefixCommitResult")
        .def_readonly("committed_tokens",
                      &kv::PrefixCommitResult::committed_tokens)
        .def_readonly("inserted_nodes",
                      &kv::PrefixCommitResult::inserted_nodes)
        .def_readonly("existing_nodes",
                      &kv::PrefixCommitResult::existing_nodes)
        .def_readonly("active_attachment_handle",
                      &kv::PrefixCommitResult::active_attachment_handle)
        .def_readonly("inserted_group_pages",
                      &kv::PrefixCommitResult::inserted_group_pages);

    py::class_<kv::PrefixEvictionResult>(m, "PrefixEvictionResult")
        .def_readonly("evicted_nodes",
                      &kv::PrefixEvictionResult::evicted_nodes)
        .def_readonly("protected_nodes",
                      &kv::PrefixEvictionResult::protected_nodes)
        .def_readonly("freed_group_entries",
                      &kv::PrefixEvictionResult::freed_group_entries)
        .def_readonly("freed_page_handles",
                      &kv::PrefixEvictionResult::freed_page_handles)
        .def_readonly("evicted_group_pages",
                      &kv::PrefixEvictionResult::evicted_group_pages);

    py::class_<kv::HostPrefixCacheStats>(m, "HostPrefixCacheStats")
        .def(py::init<>())
        .def_readwrite("resident_nodes",
                       &kv::HostPrefixCacheStats::resident_nodes)
        .def_readwrite("active_attachments",
                       &kv::HostPrefixCacheStats::active_attachments)
        .def_readwrite("pending_load_entries",
                       &kv::HostPrefixCacheStats::pending_load_entries)
        .def_readwrite("pending_load_refs",
                       &kv::HostPrefixCacheStats::pending_load_refs)
        .def_readwrite("used_group_entries",
                       &kv::HostPrefixCacheStats::used_group_entries)
        .def_readwrite("used_page_handles",
                       &kv::HostPrefixCacheStats::used_page_handles)
        .def_readwrite("lookup_hits", &kv::HostPrefixCacheStats::lookup_hits)
        .def_readwrite("lookup_misses",
                       &kv::HostPrefixCacheStats::lookup_misses)
        .def_readwrite("evicted_nodes",
                       &kv::HostPrefixCacheStats::evicted_nodes)
        .def_readwrite("eviction_protected_skips",
                       &kv::HostPrefixCacheStats::eviction_protected_skips)
        .def("__repr__", [](const kv::HostPrefixCacheStats& self) {
            return kv::ToString(self);
        });

    py::class_<kv::HostPrefixCacheConfig>(m, "HostPrefixCacheConfig")
        .def(py::init<>())
        .def_readwrite("shm_name", &kv::HostPrefixCacheConfig::shm_name)
        .def_readwrite("memfd_creator_pid",
                       &kv::HostPrefixCacheConfig::memfd_creator_pid)
        .def_readwrite("memfd_fd", &kv::HostPrefixCacheConfig::memfd_fd)
        .def_readwrite("group_specs",
                       &kv::HostPrefixCacheConfig::group_specs)
        .def_readwrite("hash_block_tokens",
                       &kv::HostPrefixCacheConfig::hash_block_tokens)
        .def_readwrite("max_nodes", &kv::HostPrefixCacheConfig::max_nodes)
        .def_readwrite("max_group_entries",
                       &kv::HostPrefixCacheConfig::max_group_entries)
        .def_readwrite("max_page_handles",
                       &kv::HostPrefixCacheConfig::max_page_handles)
        .def_readwrite("max_attachments",
                       &kv::HostPrefixCacheConfig::max_attachments);

    py::class_<kv::HostPrefixCacheCoordinator>(
        m, "HostPrefixCacheCoordinator")
        .def(py::init<kv::HostPrefixCacheConfig>(), py::arg("config"))
        .def("initialize", &kv::HostPrefixCacheCoordinator::Initialize,
             py::arg("create_region"),
             py::call_guard<py::gil_scoped_release>())
        .def("memfd_fd", &kv::HostPrefixCacheCoordinator::memfd_fd)
        .def("commit_prefix_pages",
             &kv::HostPrefixCacheCoordinator::CommitPrefixPages,
             py::arg("namespace_digest"), py::arg("token_ids"),
             py::arg("commit_tokens"), py::arg("group_pages"),
             py::arg("protect_active") = false)
        .def(
            "commit_prefix_page_ids",
            [](kv::HostPrefixCacheCoordinator& self,
               kv::PrefixDigest namespace_digest,
               const std::vector<std::int64_t>& token_ids,
               std::uint32_t commit_tokens,
               const std::vector<
                   std::pair<std::uint32_t, std::vector<std::uint32_t>>>&
                   group_page_ids,
               bool protect_active) {
                std::vector<kv::GroupCommitPages> group_pages;
                group_pages.reserve(group_page_ids.size());
                for (const auto& [group_id, page_ids] : group_page_ids) {
                    kv::GroupCommitPages group;
                    group.group_id = group_id;
                    group.pages.reserve(page_ids.size());
                    for (std::uint32_t page_id : page_ids) {
                        group.pages.push_back(kv::HostPageHandle{page_id});
                    }
                    group_pages.emplace_back(std::move(group));
                }
                return self.CommitPrefixPages(namespace_digest, token_ids,
                                              commit_tokens, group_pages,
                                              protect_active);
            },
            py::arg("namespace_digest"), py::arg("token_ids"),
            py::arg("commit_tokens"), py::arg("group_page_ids"),
            py::arg("protect_active") = false)
        .def("lookup_and_attach",
             &kv::HostPrefixCacheCoordinator::LookupAndAttach,
             py::arg("namespace_digest"), py::arg("token_ids"))
        .def("estimate_lookup",
             &kv::HostPrefixCacheCoordinator::EstimateLookup,
             py::arg("namespace_digest"), py::arg("token_ids"))
        .def("release_attachment",
             &kv::HostPrefixCacheCoordinator::ReleaseAttachment,
             py::arg("attachment_handle"))
        .def("begin_attachment_load",
             &kv::HostPrefixCacheCoordinator::BeginAttachmentLoad,
             py::arg("attachment_handle"))
        .def("end_attachment_load",
             &kv::HostPrefixCacheCoordinator::EndAttachmentLoad,
             py::arg("attachment_handle"))
        .def("evict_until_free",
             &kv::HostPrefixCacheCoordinator::EvictUntilFree,
             py::arg("min_free_nodes"),
             py::arg("min_free_group_entries"),
             py::arg("min_free_page_handles"), py::arg("max_scan_nodes"))
        .def("evict_until_releasable_pages",
             &kv::HostPrefixCacheCoordinator::EvictUntilReleasablePages,
             py::arg("requirements"), py::arg("max_scan_nodes"))
        .def("clear_unprotected",
             &kv::HostPrefixCacheCoordinator::ClearUnprotected)
        .def("clear_namespace",
             &kv::HostPrefixCacheCoordinator::ClearNamespace,
             py::arg("namespace_digest"))
        .def("count_releasable_pages",
             &kv::HostPrefixCacheCoordinator::CountReleasablePages,
             py::arg("group_id"))
        .def("get_stats", &kv::HostPrefixCacheCoordinator::GetStats)
        .def_property_readonly(
            "hash_block_tokens",
            &kv::HostPrefixCacheCoordinator::hash_block_tokens)
        .def_property_readonly(
            "commit_boundary_tokens",
            &kv::HostPrefixCacheCoordinator::commit_boundary_tokens);

    m.def("build_prefix_hash_chain", &kv::BuildPrefixHashChain,
          py::arg("namespace_digest"), py::arg("token_ids"),
          py::arg("block_tokens"));

    py::class_<kv::CompressedStateHostStats>(m,
                                             "CompressedStateHostStats")
        .def(py::init<>())
        .def_readwrite(
            "num_total_state_items",
            &kv::CompressedStateHostStats::num_total_state_items)
        .def_readwrite(
            "num_free_state_items",
            &kv::CompressedStateHostStats::num_free_state_items)
        .def_readwrite(
            "num_used_state_items",
            &kv::CompressedStateHostStats::num_used_state_items)
        .def_readwrite(
            "num_active_sequences",
            &kv::CompressedStateHostStats::num_active_sequences)
        .def_readwrite(
            "sequence_table_capacity",
            &kv::CompressedStateHostStats::sequence_table_capacity)
        .def_readwrite("total_bytes",
                       &kv::CompressedStateHostStats::total_bytes)
        .def("__repr__",
             [](const kv::CompressedStateHostStats& self) {
                 return kv::ToString(self);
             });

    py::class_<kv::CompressedStateHostConfig>(m,
                                              "CompressedStateHostConfig")
        .def(py::init<>())
        .def_readwrite("num_layers",
                       &kv::CompressedStateHostConfig::num_layers)
        .def_readwrite("num_state_items",
                       &kv::CompressedStateHostConfig::num_state_items)
        .def_readwrite("ring_size",
                       &kv::CompressedStateHostConfig::ring_size)
        .def_readwrite("state_token_bytes",
                       &kv::CompressedStateHostConfig::state_token_bytes)
        .def_readwrite(
            "sequence_table_capacity",
            &kv::CompressedStateHostConfig::sequence_table_capacity)
        .def_readwrite("alignment_bytes",
                       &kv::CompressedStateHostConfig::alignment_bytes)
        .def_readwrite(
            "logical_to_physical_layer",
            &kv::CompressedStateHostConfig::logical_to_physical_layer)
        .def_readwrite("logger_name",
                       &kv::CompressedStateHostConfig::logger_name)
        .def_readwrite("log_level",
                       &kv::CompressedStateHostConfig::log_level)
        .def("__repr__",
             [](const kv::CompressedStateHostConfig& self) {
                 return kv::ToString(self);
             });

    py::class_<kv::KVAsyncTask>(m, "KVAsyncTask")
        .def_property_readonly("id", &kv::KVAsyncTask::id)
        .def("wait", &kv::KVAsyncTask::wait)
        .def("done", &kv::KVAsyncTask::done)
        .def("result", &kv::KVAsyncTask::result);

    BindHostPagedManager<kv::DefaultHostPagedKVManager>(
        m, "DefaultHostPagedKVManager");
    BindHostPagedManager<kv::MHAHostPagedKVManager>(
        m, "MHAHostPagedKVManager");
    BindHostPagedManager<kv::MLAHostPagedKVManager>(
        m, "MLAHostPagedKVManager");
    BindHostPagedWorkerView<kv::DefaultHostPagedKVWorkerView>(
        m, "DefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<kv::MLAHostPagedKVWorkerView>(
        m, "MLAHostPagedKVWorkerView");
    BindHostPagedWorkerView<kv::MappedDefaultHostPagedKVWorkerView>(
        m, "MappedDefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<kv::MappedMLAHostPagedKVWorkerView>(
        m, "MappedMLAHostPagedKVWorkerView");
    BindSWAHostPagedWorkerView<kv::SWADefaultHostPagedKVWorkerView>(
        m, "SWADefaultHostPagedKVWorkerView");
    BindSWAHostPagedWorkerView<kv::SWAMLAHostPagedKVWorkerView>(
        m, "SWAMLAHostPagedKVWorkerView");
    BindSWAHostPagedWorkerView<kv::SWAMappedDefaultHostPagedKVWorkerView>(
        m, "SWAMappedDefaultHostPagedKVWorkerView");
    BindSWAHostPagedWorkerView<kv::SWAMappedMLAHostPagedKVWorkerView>(
        m, "SWAMappedMLAHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio4DefaultHostPagedKVWorkerView>(
        m, "CompressedRatio4DefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<kv::CompressedRatio4MLAHostPagedKVWorkerView>(
        m, "CompressedRatio4MLAHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio4MappedDefaultHostPagedKVWorkerView>(
        m, "CompressedRatio4MappedDefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio4MappedMLAHostPagedKVWorkerView>(
        m, "CompressedRatio4MappedMLAHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio128DefaultHostPagedKVWorkerView>(
        m, "CompressedRatio128DefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<kv::CompressedRatio128MLAHostPagedKVWorkerView>(
        m, "CompressedRatio128MLAHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio128MappedDefaultHostPagedKVWorkerView>(
        m, "CompressedRatio128MappedDefaultHostPagedKVWorkerView");
    BindHostPagedWorkerView<
        kv::CompressedRatio128MappedMLAHostPagedKVWorkerView>(
        m, "CompressedRatio128MappedMLAHostPagedKVWorkerView");
    BindCompressedStateHostManager<kv::OverlapCompressedState4HostManager>(
        m, "OverlapCompressedState4HostManager");
    BindCompressedStateHostManager<kv::NonOverlapCompressedState4HostManager>(
        m, "NonOverlapCompressedState4HostManager");
    BindCompressedStateHostManager<kv::OverlapCompressedState128HostManager>(
        m, "OverlapCompressedState128HostManager");
    BindCompressedStateHostManager<kv::NonOverlapCompressedState128HostManager>(
        m, "NonOverlapCompressedState128HostManager");

    py::class_<Parameter_Server>(m, "Parameter_Server")
        .def(py::init<const std::string&, bool, bool, std::vector<int>>(),
             py::arg("log_level"), py::arg("enable_hugetlbfs"),
             py::arg("enable_thp") = false,
             py::arg("allowed_numa_nodes") = std::vector<int>{})
        // Init reads every weight file (minutes, blocking I/O) and touches no
        // Python state, so it must not hold the GIL: holding it starves the
        // server's restart-coordinator heartbeat thread for the whole load
        // and a 2-node startup kills itself at PEER_DEAD_S while both nodes
        // load concurrently.
        .def("Init", &Parameter_Server::Init,
             py::arg("shm_name"), py::arg("tensor_meta_shm_name"),
             py::arg("byte_size"), py::arg("model_weights_path"),
             py::arg("state_dict_name_map"),
             py::arg("weight_json_files") = std::vector<std::string>{},
             py::arg("unserved_tensor_names") = std::vector<std::string>{},
             py::call_guard<py::gil_scoped_release>())
        .def("get_skeleton_state_dict",
             &Parameter_Server::get_skeleton_state_dict)
        .def("get_fp8_state_dict", &Parameter_Server::get_fp8_state_dict)
        .def("byte_size", &Parameter_Server::byte_size)
        .def("module_weights_shm", &Parameter_Server::module_weights_shm)
        .def("weights_memfd_fd", &Parameter_Server::weights_memfd_fd)
        .def("tensor_meta_memfd_fd", &Parameter_Server::tensor_meta_memfd_fd);

    m.def(
        "set_data",
        [](torch::Tensor& dst, torch::Tensor& src) {
            dst.set_data(src);
            return dst;
        },
        "Set the data for the KV storage.");

    m.def("host_empty_cache", &at::cuda::CachingHostAllocator_emptyCache,
          "Empty the cache of caching host allocator");
    m.def("plan_host_registration_segments",
          &plan_host_registration_segments, py::arg("tensor_extents"),
          py::arg("total_bytes"), py::arg("max_segment_bytes"),
          py::arg("page_bytes"),
          "cudaHostRegister segments [begin, end) that never cut a tensor.");
    m.attr("MAX_HOST_REGISTRATION_BYTES") = kMaxHostRegistrationBytes;
    // Add version info
    m.attr("__version__") = "0.1.0";
}
