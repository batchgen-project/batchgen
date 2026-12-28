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

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <torch/extension.h>
#include <torch/torch.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <condition_variable>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <queue>
#include <spdlog/spdlog.h>
#include <string>
#include <thread>
#include <torch/extension.h>
#include <torch/torch.h>
#include <unordered_map>
#include <vector>

#include "../data_structures.h"
#include "../utils.h"
#include "GPU_Weight_Buffer.h"

using module_weight_tensor_map = std::unordered_map<std::string, torch::Tensor>;
using weight_buffers = std::vector<module_weight_tensor_map>;

namespace {
// Helper function to determine the dtype for a specific tensor.
// Priority: 1) tensor_dtypes[module_type][buffer_name]
//           2) weight_dtypes[module_type]
//           3) basic_config.weight_dtype_torch
torch::Dtype get_tensor_dtype(
    const GPU_Buffer_Config& gpu_config,
    const Basic_Config& basic_config,
    const std::string& module_type,
    const std::string& buffer_name) {

    // 1. Check per-tensor dtype override
    auto module_it = gpu_config.tensor_dtypes.find(module_type);
    if (module_it != gpu_config.tensor_dtypes.end()) {
        auto tensor_it = module_it->second.find(buffer_name);
        if (tensor_it != module_it->second.end()) {
            return tensor_it->second;
        }
    }

    // 2. Check per-module dtype
    auto dtype_it = gpu_config.weight_dtypes.find(module_type);
    if (dtype_it != gpu_config.weight_dtypes.end()) {
        return dtype_it->second;
    }

    // 3. Fall back to global weight dtype
    return basic_config.weight_dtype_torch;
}
}  // namespace

// Appends `count` slots of `module_type`, all carved from ONE zeroed
// allocation. A slot holds the type's tensors (module_shapes, ordered by
// name) as views at 256-byte-aligned offsets of a fixed per-slot stride, so
// every rank lays a type's ring out identically. A grow adds a new
// allocation and never moves an existing slot: a pointer captured by a CUDA
// graph stays valid, and an allocation is freed when its last view drops.
// The caller serialises access (holds mutex_, or runs before the producer).
void GPU_Weight_Buffer::append_ring_slots_(const std::string& module_type,
                                          int64_t count) {
    auto& buffers = this->buffers_[module_type];
    if (count <= 0) {
        return;
    }
    const auto& config = this->engine_config_.gpu_buffer_config;
    auto shapes = config.module_shapes.find(module_type);
    if (shapes == config.module_shapes.end() || shapes->second.empty()) {
        // A type without module_shapes has slots but no tensors, as before.
        buffers.resize(buffers.size() + static_cast<size_t>(count));
        return;
    }
    struct Field {
        std::string name;
        std::vector<int64_t> shape;
        torch::Dtype dtype;
        int64_t offset;
        int64_t nbytes;
    };
    constexpr int64_t kAlign = 256;
    std::vector<std::string> names;
    names.reserve(shapes->second.size());
    for (const auto& entry : shapes->second) {
        names.push_back(entry.first);
    }
    std::sort(names.begin(), names.end());
    std::vector<Field> fields;
    fields.reserve(names.size());
    // Field-major arenas: one contiguous block PER FIELD across all slots,
    // instead of one block per slot. Every consumer reads per-field tensors
    // (the HtoD producer copies field by field and the GEMM paths take
    // per-slot pointers), and a run of consecutive slots then exposes each
    // field as one dense [slots, *shape] region whenever the field's byte
    // size is already kAlign-aligned - which is what a grouped GEMM that
    // requires a dense [groups, N, K] operand consumes directly.
    int64_t total = 0;
    for (const auto& name : names) {
        const auto& shape = shapes->second.at(name);
        const torch::Dtype dtype = get_tensor_dtype(
            config, this->engine_config_.basic_config, module_type, name);
        int64_t numel = 1;
        for (const int64_t dim : shape) {
            numel *= dim;
        }
        const int64_t nbytes =
            numel * static_cast<int64_t>(c10::elementSize(dtype));
        const int64_t field_stride = (nbytes + kAlign - 1) / kAlign * kAlign;
        // Field{offset = this field's block base, nbytes}; the per-slot
        // stride within the block is field_stride.
        fields.push_back(Field{name, shape, dtype, total, nbytes});
        total += count * field_stride;
    }
    const auto options =
        torch::TensorOptions()
            .dtype(torch::kUInt8)
            .device(torch::kCUDA, this->engine_config_.basic_config.device)
            .requires_grad(false);
    // The segment is VMM-backed so the replica transport can export it to
    // node peers as a POSIX fd mapping of exactly this range (slice 2c). The
    // tensor view keeps the VA reserved even while decode borrows the pages.
    // Field-major layout: a slot is several per-field ranges rather than one
    // contiguous span, so the replica pull addresses records through the
    // per-field table (ring_field_layout) instead of one slot stride.
    const int device = this->engine_config_.basic_config.device;
    auto backing =
        std::make_shared<batchgen_vmm::VmmRingSegment>(device, total);
    const torch::Tensor storage = torch::from_blob(
        backing->data(), {total}, [backing](void*) {}, options);
    this->segments_[module_type].push_back(storage);
    this->segment_backings_[module_type].push_back(backing);
    auto& layout = this->segment_fields_[module_type];
    layout.clear();
    for (const Field& field : fields) {
        const int64_t field_stride =
            (field.nbytes + kAlign - 1) / kAlign * kAlign;
        layout.push_back(RingFieldRange{field.offset, field_stride,
                                        field.nbytes});
    }
    buffers.reserve(buffers.size() + static_cast<size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
        module_weight_tensor_map slot;
        for (const Field& field : fields) {
            const int64_t field_stride =
                (field.nbytes + kAlign - 1) / kAlign * kAlign;
            slot[field.name] = storage
                                   .narrow(0,
                                           field.offset +
                                               index * field_stride,
                                           field.nbytes)
                                   .view(field.dtype)
                                   .view(field.shape);
        }
        buffers.push_back(std::move(slot));
    }
}

GPU_Weight_Buffer::GPU_Weight_Buffer(EngineConfig& engine_config,
                                     ModelConfig& model_config)
    : engine_config_(engine_config), model_config_(model_config) {
    this->logger_ = init_logger(
        this->engine_config_.basic_config.log_level,
        "GPU_Weight_Buffer" +
            std::to_string(this->engine_config_.basic_config.device));
    this->logger_->info("GPU_Weight_Buffer Instantiated.");
};

GPU_Weight_Buffer::~GPU_Weight_Buffer() {
    cudaSetDevice(this->engine_config_.basic_config.device);
    std::lock_guard<std::mutex> lock(this->mutex_);
    for (auto& pending : this->pending_releases_) {
        if (pending.event != nullptr) {
            cudaEventSynchronize(pending.event);
            cudaEventDestroy(pending.event);
        }
    }
}

void GPU_Weight_Buffer::synchronizePendingReleasesLocked() {
    for (auto& pending : this->pending_releases_) {
        if (pending.event != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(pending.event));
            CUDA_CHECK(cudaEventDestroy(pending.event));
        }
    }
    this->pending_releases_.clear();
}

void GPU_Weight_Buffer::drainPendingReleasesLocked() {
    // Teardown path: the caller has already run the group barrier, so a
    // still-armed peer gate has no peer left to wait for.
    while (!this->pending_releases_.empty()) {
        PendingRelease& pending = this->pending_releases_.front();
        if (pending.event != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(pending.event));
            CUDA_CHECK(cudaEventDestroy(pending.event));
            pending.event = nullptr;
        }
        for (const auto& [module_type, buffer_idx] : pending.slots) {
            this->slots_.reclaim(
                module_type, buffer_idx,
                [](const std::string&, int64_t, int64_t) { return true; });
        }
        this->pending_releases_.pop_front();
    }
}

void GPU_Weight_Buffer::bumpProgressLocked() {
    ++this->progress_epoch_;
    this->cv_.notify_all();
}

void GPU_Weight_Buffer::waitWithoutStallLocked(
    std::unique_lock<std::mutex>& lock, const std::string& waiting_for,
    const std::function<bool()>& ready) {
    uint64_t seen = this->progress_epoch_;
    auto last_progress = std::chrono::steady_clock::now();
    while (true) {
        this->throwIfProducerFailedLocked();
        if (ready()) {
            return;
        }
        const auto deadline = last_progress + kStallTimeout;
        if (std::chrono::steady_clock::now() >= deadline) {
            const std::string message =
                "Weight stream stalled waiting for " + waiting_for +
                ": no slot landed, no skip was retired and the producer did "
                "not change state for " +
                std::to_string(kStallTimeout.count()) + " s (" +
                this->slots_.describe_passes() +
                "). Held: " + this->slots_.describe_held();
            this->logger_->error("{}", message);
            throw std::runtime_error(message);
        }
        this->cv_.wait_until(lock, deadline, [this, seen, &ready] {
            return this->progress_epoch_ != seen ||
                   this->producer_failure_.has_value() || ready();
        });
        if (this->progress_epoch_ != seen) {
            seen = this->progress_epoch_;
            last_progress = std::chrono::steady_clock::now();
        }
    }
}

module_weight_tensor_map GPU_Weight_Buffer::peek_slot_views(
    const std::string& module_type, int64_t buffer_idx) const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    auto found = this->buffers_.find(module_type);
    if (found == this->buffers_.end() || buffer_idx < 0 ||
        buffer_idx >= static_cast<int64_t>(found->second.size())) {
        throw std::out_of_range("peek_slot_views: no slot " +
                                std::to_string(buffer_idx) + " of " +
                                module_type);
    }
    return found->second[static_cast<size_t>(buffer_idx)];
}

void GPU_Weight_Buffer::set_peer_release_gate(
    std::function<bool(const std::string&, int64_t, int64_t)> gate) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->peer_release_gate_ = std::move(gate);
}

void GPU_Weight_Buffer::arm_peer_release_gate(const std::string& module_type,
                                              int64_t index, int64_t frame) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->slots_.arm_reclaim_gate(module_type, index, frame);
}

void GPU_Weight_Buffer::reclaimCompletedReleasesLocked() {
    for (auto it = this->pending_releases_.begin();
         it != this->pending_releases_.end();) {
        if (it->event != nullptr) {
            const cudaError_t status = cudaEventQuery(it->event);
            if (status == cudaErrorNotReady) {
                ++it;
                continue;
            }
            CUDA_CHECK(status);
            CUDA_CHECK(cudaEventDestroy(it->event));
            it->event = nullptr;
        }
        // The event completed. A peer-gated slot (a HostShared module whose
        // frame some member has not finished reading) stays PENDING_RELEASE
        // until the gate passes; the entry is kept with event == nullptr.
        std::vector<std::pair<std::string, int64_t>> still_gated;
        for (const auto& [module_type, buffer_idx] : it->slots) {
            static const std::function<bool(const std::string&, int64_t,
                                            int64_t)>
                kUngated = [](const std::string&, int64_t, int64_t) {
                    return true;
                };
            const bool reclaimed = this->slots_.reclaim(
                module_type, buffer_idx,
                this->peer_release_gate_ ? this->peer_release_gate_
                                         : kUngated);
            if (!reclaimed) {
                still_gated.emplace_back(module_type, buffer_idx);
            }
        }
        if (still_gated.empty()) {
            it = this->pending_releases_.erase(it);
        } else {
            it->slots = std::move(still_gated);
            ++it;
        }
    }
}

void GPU_Weight_Buffer::reset_weight_stream_profile(bool enabled) {
    std::lock_guard<std::mutex> lock(this->weight_profile_mutex_);
    this->weight_profile_enabled_ = enabled;
    this->weight_profile_requests_.clear();
    this->weight_profile_wait_seconds_.clear();
}

pybind11::dict GPU_Weight_Buffer::get_weight_stream_profile() {
    std::lock_guard<std::mutex> lock(this->weight_profile_mutex_);
    pybind11::dict result;
    result["enabled"] = this->weight_profile_enabled_;
    pybind11::dict by_type;
    for (const auto& [module_type, requests] :
         this->weight_profile_requests_) {
        pybind11::dict entry;
        entry["requests"] = requests;
        entry["wait_s"] = this->weight_profile_wait_seconds_[module_type];
        by_type[module_type.c_str()] = entry;
    }
    result["by_type"] = by_type;
    return result;
}

void GPU_Weight_Buffer::Init() {
    auto& num_buffers =
        this->engine_config_.gpu_buffer_config
            .num_prefill_module_buffer;  // TODO: {"attn": 1, "routed_expert":
                                         // 160, "shared_expert": 1}
    for (auto& [module_type, num_buffer] : num_buffers) {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->buffers_[module_type].clear();
        this->segments_[module_type].clear();
        this->segment_backings_[module_type].clear();
        this->slots_.reset_type(module_type, num_buffer);
        this->append_ring_slots_(module_type, num_buffer);
    }
};

void GPU_Weight_Buffer::resize_buffer() {
    auto& num_buffers =
        this->engine_config_.gpu_buffer_config
            .num_decoding_module_buffer;  // {"attn": 1, "routed_expert": 160,
                                          // "shared_expert": 1}
    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        const int64_t to_add_buffer =
            num_buffers["routed_expert"] -
            static_cast<int64_t>(this->buffers_["routed_expert"].size());
        this->append_ring_slots_("routed_expert", to_add_buffer);
        this->slots_.grow_type(
            "routed_expert",
            static_cast<int64_t>(this->buffers_["routed_expert"].size()));
    }
}

std::optional<
    std::pair<std::reference_wrapper<module_weight_tensor_map>, int64_t>>
GPU_Weight_Buffer::acquireEmptyBuffer(const std::string& module_type) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->requirePrefillMappedLocked();
    this->reclaimCompletedReleasesLocked();
    const std::optional<int64_t> buffer_idx = this->slots_.reserve(module_type);
    if (!buffer_idx.has_value()) {
        return std::nullopt;
    }
    this->logger_->debug("Acquired empty buffer: type={}, idx={}",
                         module_type, *buffer_idx);
    return std::make_pair(std::ref(this->buffers_[module_type][*buffer_idx]),
                          *buffer_idx);
};

void GPU_Weight_Buffer::releaseBuffer(const std::string& module_name) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    const auto [slot, deferred] = this->slots_.release(module_name);
    if (deferred) {
        // Reclaim-gated slot (cross broadcast may still read it): park it
        // for the gated drain instead of handing it back to the producer.
        this->pending_releases_.push_back(
            PendingRelease{nullptr, {{slot.module_type, slot.index}}});
    }
    this->logger_->debug("Released buffer: module={}, type={}, idx={}",
                         module_name, slot.module_type, slot.index);
};

void GPU_Weight_Buffer::releaseBuffersAsync(
    const std::vector<std::string>& module_names,
    cudaStream_t consumer_stream) {
    if (module_names.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(this->mutex_);
    cudaEvent_t completion_event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(
        &completion_event, cudaEventDisableTiming));
    const cudaError_t record_status =
        cudaEventRecord(completion_event, consumer_stream);
    if (record_status != cudaSuccess) {
        cudaEventDestroy(completion_event);
        CUDA_CHECK(record_status);
    }

    // All or nothing: every name must be LEASED, none duplicated.
    std::vector<WeightSlotTable::SlotRef> refs;
    try {
        refs = this->slots_.release_async(module_names);
    } catch (...) {
        cudaEventDestroy(completion_event);
        throw;
    }
    std::vector<std::pair<std::string, int64_t>> slots;
    slots.reserve(refs.size());
    for (const auto& ref : refs) {
        slots.emplace_back(ref.module_type, ref.index);
    }
    this->pending_releases_.push_back(
        PendingRelease{completion_event, std::move(slots)});
    this->logger_->debug(
        "Queued asynchronous release for {} weight buffers",
        module_names.size());
}

module_weight_tensor_map GPU_Weight_Buffer::get_weights(
    const std::string& module_name) {
    this->logger_->debug("Get weights: {}", module_name);
    const auto start_time = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(this->mutex_);
    // check_lease throws at once for a module that can never be leased in
    // this pass, so the wait only covers FILLING and not yet produced.
    this->waitWithoutStallLocked(lock, module_name, [this, &module_name] {
        this->requirePrefillMappedLocked();
        return this->slots_.check_lease(module_name) ==
               WeightLeaseCheck::kReady;
    });
    const auto slot = this->slots_.lease(module_name);
    const auto wait_end = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> profile_lock(this->weight_profile_mutex_);
        if (this->weight_profile_enabled_) {
            this->weight_profile_requests_[slot.module_type] += 1;
            this->weight_profile_wait_seconds_[slot.module_type] +=
                std::chrono::duration<double>(wait_end - start_time).count();
        }
    }
    return this->buffers_.at(slot.module_type).at(slot.index);
}

int64_t GPU_Weight_Buffer::begin_pass(bool produce_only) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    const int64_t pass = this->slots_.begin_pass();
    if (produce_only && pass != 0) {
        this->slots_.mark_produce_only(pass);
    }
    return pass;
}

bool GPU_Weight_Buffer::pass_produce_only(int64_t pass) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    return this->slots_.produce_only(pass);
}

void GPU_Weight_Buffer::decline_produce_only(const std::string& module_type,
                                             const std::string& module_name) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->slots_.decline_produce_only(module_type, module_name);
    this->bumpProgressLocked();
}

void GPU_Weight_Buffer::release_unconsumed(const std::string& module_name,
                                           int64_t pass, int64_t frame) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    const auto ref = this->slots_.release_unconsumed(module_name, pass, frame);
    // No consumer event: the entry is immediately reclaimable once every
    // peer has passed barrier B of the record's frame.
    this->pending_releases_.push_back(PendingRelease{
        nullptr, {{ref.module_type, ref.index}}});
    this->cv_.notify_all();
}

GPU_Weight_Buffer::SkipCounts GPU_Weight_Buffer::cancel_pass(int64_t pass) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    const SkipCounts counts = this->slots_.cancel_pass(pass);
    this->cv_.notify_all();
    return counts;
}

void GPU_Weight_Buffer::wait_pass_drained(int64_t pass) {
    if (pass == 0) {
        return;
    }
    std::unique_lock<std::mutex> lock(this->mutex_);
    const auto current = this->slots_.current_pass();
    if (!current.has_value() || *current != pass) {
        throw std::runtime_error(
            "Cannot end weight pass " + std::to_string(pass) +
            ": it is not the oldest open pass (" +
            this->slots_.describe_passes() + ")");
    }
    // The producer retires the pass's pending skips on its way past its end.
    this->waitWithoutStallLocked(
        lock, "the end of weight pass " + std::to_string(pass),
        [this, pass] {
            return this->slots_.producer_finished(pass) &&
                   this->slots_.count_in_pass(pass,
                                              WeightSlotState::kFilling) == 0;
        });
    // A forward boundary: waiting for the consumer's release events is
    // fine, and a peer-gated release is reclaimed only once every member
    // has passed barrier B of its frame -- reclaiming earlier would let the
    // next pass overwrite a slot a slower peer is still reading.
    this->drainPendingReleasesGatedLocked(lock);
}

void GPU_Weight_Buffer::drainPendingReleasesGatedLocked(
    std::unique_lock<std::mutex>& lock) {
    const auto deadline = std::chrono::steady_clock::now() + kStallTimeout;
    for (;;) {
        for (auto it = this->pending_releases_.begin();
             it != this->pending_releases_.end();) {
            if (it->event != nullptr) {
                CUDA_CHECK(cudaEventSynchronize(it->event));
                CUDA_CHECK(cudaEventDestroy(it->event));
                it->event = nullptr;
            }
            static const std::function<bool(const std::string&, int64_t,
                                            int64_t)>
                kUngated = [](const std::string&, int64_t, int64_t) {
                    return true;
                };
            std::vector<std::pair<std::string, int64_t>> still_gated;
            for (const auto& [module_type, buffer_idx] : it->slots) {
                if (!this->slots_.reclaim(module_type, buffer_idx,
                                          this->peer_release_gate_
                                              ? this->peer_release_gate_
                                              : kUngated)) {
                    still_gated.emplace_back(module_type, buffer_idx);
                }
            }
            if (still_gated.empty()) {
                it = this->pending_releases_.erase(it);
            } else {
                it->slots = std::move(still_gated);
                ++it;
            }
        }
        if (this->pending_releases_.empty()) {
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream held;
            for (const auto& pending : this->pending_releases_) {
                for (const auto& [module_type, buffer_idx] : pending.slots) {
                    held << " " << module_type << "[" << buffer_idx << "]";
                }
            }
            throw std::runtime_error(
                "peer-gated weight releases did not clear within the stall "
                "timeout; a group member is not passing barrier B. Gated:" +
                held.str());
        }
        // Gate progress comes from peers writing the shared control block,
        // which never notifies this condition variable: poll.
        this->cv_.wait_for(lock, std::chrono::milliseconds(50));
    }
}

WeightSlotTable::PassSummary GPU_Weight_Buffer::end_pass(int64_t pass) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->throwIfProducerFailedLocked();
    return this->slots_.end_pass(pass);
}

WeightSlotTable::AbortCounts GPU_Weight_Buffer::abort_passes(
    bool lose_schedule) {
    // The forward that leased a slot died with its kernels possibly still
    // queued: none of its slots is reusable before they finish.
    CUDA_CHECK(cudaSetDevice(this->engine_config_.basic_config.device));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::lock_guard<std::mutex> lock(this->mutex_);
    // Every release event has completed; the table frees the slots.
    this->synchronizePendingReleasesLocked();
    const WeightSlotTable::AbortCounts counts =
        this->slots_.abort(lose_schedule);
    // A waiter left in get_weights finds no open pass and throws.
    this->bumpProgressLocked();
    return counts;
}

WeightSlotTable::Production GPU_Weight_Buffer::next_production(
    const std::string& module_type) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    return this->slots_.next_production(module_type);
}

void GPU_Weight_Buffer::retire_skip(const std::string& module_type,
                                    const std::string& module_name) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->slots_.retire_skip(module_type, module_name);
    this->bumpProgressLocked();
}

void GPU_Weight_Buffer::note_producer_progress() {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->bumpProgressLocked();
}

void GPU_Weight_Buffer::throwIfProducerFailedLocked() const {
    if (this->producer_failure_.has_value()) {
        throw std::runtime_error("HtoD producer failed: " +
                                 *this->producer_failure_);
    }
}

WeightProduction GPU_Weight_Buffer::claim_for_copy(
    const std::string& module_type, int64_t buffer_idx,
    const std::string& module_name) {
    // One critical section with skip_modules() and cancel_pass(): a skip
    // lands either before this check (pending) or after the slot is named
    // (release-on-landing).
    std::lock_guard<std::mutex> lock(this->mutex_);
    const WeightProduction claim =
        this->slots_.claim(module_type, buffer_idx, module_name);
    this->bumpProgressLocked();
    return claim;
}

void GPU_Weight_Buffer::abandon(const std::string& module_type,
                                int64_t buffer_idx) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->slots_.abandon(module_type, buffer_idx);
}

bool GPU_Weight_Buffer::weights_copy_complete(const std::string& module_type,
                                              const std::string& module_name,
                                              int64_t buffer_idx) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    if (this->slots_.name_at(module_type, buffer_idx) != module_name) {
        throw std::runtime_error(
            "Copy of " + module_name + " landed in " + module_type + "[" +
            std::to_string(buffer_idx) + "], which holds " +
            this->slots_.name_at(module_type, buffer_idx) +
            ". Held: " + this->slots_.describe_held());
    }
    const bool present = this->slots_.landed(module_type, buffer_idx);
    this->logger_->debug("Module: {} is in buffer: {} (present={})",
                         module_name, buffer_idx, present);
    this->bumpProgressLocked();
    return present;
};

void GPU_Weight_Buffer::record_producer_failure(const std::string& module_type,
                                                int64_t buffer_idx,
                                                const std::string& message) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->producer_failure_ = message;
    if (buffer_idx >= 0 && buffer_idx < this->slots_.slot_count(module_type) &&
        this->slots_.state_at(module_type, buffer_idx) ==
            WeightSlotState::kFilling) {
        this->slots_.abandon(module_type, buffer_idx);
    }
    this->cv_.notify_all();
}

void GPU_Weight_Buffer::clear_producer_failure() {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->producer_failure_.reset();
}

std::optional<std::string> GPU_Weight_Buffer::producer_failure() const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    return this->producer_failure_;
}

GPU_Weight_Buffer::SkipCounts GPU_Weight_Buffer::skip_modules(
    const std::vector<std::string>& module_names) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->throwIfProducerFailedLocked();
    // Validate every name before changing any slot.
    std::unordered_set<std::string> unique_names;
    for (const auto& module_name : module_names) {
        if (!unique_names.insert(module_name).second) {
            throw std::runtime_error("Duplicate module in weight skip: " +
                                     module_name);
        }
        this->slots_.check_skip(module_name);
    }
    SkipCounts counts;
    for (const auto& module_name : module_names) {
        switch (this->slots_.skip(module_name)) {
            case WeightSkipOutcome::kFreedPresent:
                ++counts.freed_present;
                break;
            case WeightSkipOutcome::kReleaseOnLanding:
                ++counts.release_on_landing;
                break;
            case WeightSkipOutcome::kPending:
                ++counts.pending;
                break;
        }
    }
    // As cancel_pass: a waiter on a module just skipped re-checks and throws.
    this->cv_.notify_all();
    return counts;
}

std::vector<torch::Tensor> GPU_Weight_Buffer::ring_segments(
    const std::string& module_type) const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->requirePrefillMappedLocked();
    auto found = this->segments_.find(module_type);
    return found == this->segments_.end() ? std::vector<torch::Tensor>{}
                                          : found->second;
}

std::pair<int, int64_t> GPU_Weight_Buffer::ring_segment_export_fd(
    const std::string& module_type) const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->requirePrefillMappedLocked();
    auto found = this->segment_backings_.find(module_type);
    if (found == this->segment_backings_.end() || found->second.size() != 1) {
        throw std::runtime_error(
            "ring_segment_export_fd needs exactly one segment of " +
            module_type + ", have " +
            std::to_string(found == this->segment_backings_.end()
                               ? 0
                               : found->second.size()));
    }
    const auto& backing = found->second.front();
    return {backing->export_fd(),
            static_cast<int64_t>(backing->mapped_bytes())};
}

std::pair<void*, int64_t> GPU_Weight_Buffer::ring_segment_base(
    const std::string& module_type) const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->requirePrefillMappedLocked();
    auto found = this->segment_backings_.find(module_type);
    if (found == this->segment_backings_.end() || found->second.size() != 1) {
        throw std::runtime_error(
            "ring_segment_base needs exactly one segment of " + module_type);
    }
    const auto& backing = found->second.front();
    return {backing->data(), static_cast<int64_t>(backing->mapped_bytes())};
}

std::vector<GPU_Weight_Buffer::RingFieldRange>
GPU_Weight_Buffer::ring_field_layout(const std::string& module_type) const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    auto found = this->segment_fields_.find(module_type);
    return found == this->segment_fields_.end()
               ? std::vector<RingFieldRange>{}
               : found->second;
}

GPU_Weight_Buffer::SlotSnapshot GPU_Weight_Buffer::slot_snapshot() const {
    std::lock_guard<std::mutex> lock(this->mutex_);
    SlotSnapshot snapshot;
    for (const auto& module_type : this->slots_.module_types()) {
        auto& counts = snapshot.counts[module_type];
        counts.resize(kWeightSlotStateCount, 0);
        for (int state = 0; state < kWeightSlotStateCount; ++state) {
            counts[state] = this->slots_.count(
                module_type, static_cast<WeightSlotState>(state));
        }
    }
    snapshot.held = this->slots_.held();
    snapshot.open_passes = this->slots_.open_passes();
    snapshot.cursors = this->slots_.cursors();
    snapshot.pass_counts = this->slots_.pass_counts();
    snapshot.schedule_lost = this->slots_.schedule_lost();
    return snapshot;
}


// void GPU_Weight_Buffer::reset_prefill_buffer() {
// //     auto& num_buffers =
//         this->engine_config_.gpu_buffer_config
//             .num_prefill_module_buffer;  // {"attn": 1, "routed_expert": 160,
//                                          // "shared_expert": 1}
//     auto options =
//         torch::TensorOptions()
//             .dtype(this->engine_config_.basic_config.weight_dtype_torch)
//             .device(torch::kCUDA, this->engine_config_.basic_config.device)
//             .requires_grad(false)
//             .memory_format(torch::MemoryFormat::Contiguous);
//     {
//         std::lock_guard<std::mutex> lock(this->mutex_);
//         // reset the buffer size as the prefill buffer size.
//         this->buffers_["routed_expert"].clear();
//         this->buffers_["routed_expert"].resize(num_buffers["routed_expert"]);
//         for (auto& [buffer_name, buffer_shape] :
//              buffer_shapes["routed_expert"]) {
//             for (int64_t buffer_idx = 0;
//                  buffer_idx < num_buffers["routed_expert"]; buffer_idx++) {
//                 if (buffer_name.find("norm") == std::string::npos) {
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::zeros(buffer_shape, options);
//                 } else {
//                     auto bf16_options =
//                         torch::TensorOptions()
//                             .dtype(torch::kBFloat16)
//                             .device(torch::kCUDA,
//                                     this->engine_config_.basic_config.device)
//                             .requires_grad(false)
//                             .memory_format(torch::MemoryFormat::Contiguous);
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::ones(buffer_shape, bf16_options);
//                 }
//             }
//         }
//         this->module_in_buffers_.clear();

//         // Set all buffer status to 0.
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->buffer_status_[module_type].clear();
//             this->buffer_status_[module_type].resize(num_buffer, 0);
//         }
//         // Log the buffer status and size of each buffer.
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->logger_->debug("Module type: {}, Number of buffer: {}",
//                                  module_type, num_buffer);
//             for (int64_t buffer_idx = 0; buffer_idx < num_buffer;
//                  buffer_idx++) {
//                 this->logger_->debug(
//                     "Buffer_idx: {}, Buffer status: {}", buffer_idx,
//                     this->buffer_status_[module_type][buffer_idx]);
//             }
//         }
//     }
// }

// void GPU_Weight_Buffer::reset_prefill_buffer() {
// //     auto& num_buffers = this->engine_config_.gpu_buffer_config.num_prefill_module_buffer;
    
//     auto options = torch::TensorOptions()
//         .dtype(this->engine_config_.basic_config.weight_dtype_torch)
//         .device(torch::kCUDA, this->engine_config_.basic_config.device)
//         .requires_grad(false)
//         .memory_format(torch::MemoryFormat::Contiguous);
    
//     auto bf16_options = torch::TensorOptions()
//         .dtype(torch::kBFloat16)
//         .device(torch::kCUDA, this->engine_config_.basic_config.device)
//         .requires_grad(false)
//         .memory_format(torch::MemoryFormat::Contiguous);
    
//     {
//         std::lock_guard<std::mutex> lock(this->mutex_);
        
//         // Step 1: Log initial memory state
//         size_t memory_before = 0;
//         if (torch::cuda::is_available()) {
//             size_t free_bytes, total_bytes;
//             cudaSetDevice(this->engine_config_.basic_config.device);
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             memory_before = total_bytes - free_bytes;
//             this->logger_->info("Prefill reset - Memory before: {} MB", 
//                               memory_before / (1024.0 * 1024.0));
//         }
        
//         // Step 2: Explicitly release ALL existing tensors
//         for (auto& [buffer_type, buffer_vector] : this->buffers_) {
//             for (auto& module_map : buffer_vector) {
//                 for (auto& [name, tensor] : module_map) {
//                     tensor = torch::Tensor();
//                 }
//                 module_map.clear();
//             }
//             buffer_vector.clear();
//             buffer_vector.shrink_to_fit();
//         }
        
//         // Step 3: Clear module mappings
//         this->module_in_buffers_.clear();
        
//         // Step 4: Force CUDA synchronization and cleanup
//         if (torch::cuda::is_available()) {
//             // Use CUDA runtime API
//             cudaDeviceSynchronize();
            
//             // Empty the cache
//             c10::cuda::CUDACachingAllocator::emptyCache();
            
//             // Log memory after clearing
//             size_t free_bytes, total_bytes;
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             size_t memory_after_clear = total_bytes - free_bytes;
//             this->logger_->info("Prefill reset - Memory after clearing: {} MB (freed: {} MB)", 
//                               memory_after_clear / (1024.0 * 1024.0),
//                               (memory_before - memory_after_clear) / (1024.0 * 1024.0));
//         }
        
//         // Step 5: Create new prefill buffers
//         this->buffers_["routed_expert"].reserve(num_buffers["routed_expert"]);
//         this->buffers_["routed_expert"].resize(num_buffers["routed_expert"]);
        
//         // Pre-calculate norm buffer names
//         std::unordered_set<std::string> norm_buffers;
//         for (const auto& [buffer_name, buffer_shape] : buffer_shapes["routed_expert"]) {
//             if (buffer_name.find("norm") != std::string::npos) {
//                 norm_buffers.insert(buffer_name);
//             }
//         }
        
//         // Create tensors
//         for (auto& [buffer_name, buffer_shape] : buffer_shapes["routed_expert"]) {
//             bool is_norm = norm_buffers.count(buffer_name) > 0;
            
//             for (int64_t buffer_idx = 0; buffer_idx < num_buffers["routed_expert"]; buffer_idx++) {
//                 if (!is_norm) {
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::zeros(buffer_shape, options);
//                 } else {
//                     // Use bf16 for norm layers in prefill
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::ones(buffer_shape, bf16_options);
//                 }
//             }
//         }
        
//         // Step 6: Reset buffer status
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->buffer_status_[module_type].clear();
//             this->buffer_status_[module_type].shrink_to_fit();
//             this->buffer_status_[module_type].resize(num_buffer, 0);
//         }
        
//         // Step 7: Final memory check
//         if (torch::cuda::is_available()) {
//             size_t free_bytes, total_bytes;
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             size_t memory_final = total_bytes - free_bytes;
//             this->logger_->info("Prefill reset - Memory after recreation: {} MB (net change: {} MB)", 
//                               memory_final / (1024.0 * 1024.0),
//                               (static_cast<int64_t>(memory_final) - static_cast<int64_t>(memory_before)) / (1024.0 * 1024.0));
//         }
        
//         this->logger_->info("Prefill buffer reset complete");
//     }
// }

void GPU_Weight_Buffer::requirePrefillMappedLocked() const {
    if (prefill_suspended_) {
        throw std::runtime_error("Prefill weight ring is suspended");
    }
}

void GPU_Weight_Buffer::suspend_prefill_buffer() {
    std::lock_guard<std::mutex> lock(mutex_);
    slots_.require_no_open_pass("suspend the prefill weight ring");
    synchronizePendingReleasesLocked();
    // Fail closed even if a driver error interrupts a multi-segment switch.
    prefill_suspended_ = true;
    for (const auto& [type, segments] : segment_backings_) {
        for (const auto& segment : segments) segment->suspend();
    }
}

void GPU_Weight_Buffer::resume_prefill_buffer() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!prefill_suspended_) return;
    slots_.require_no_open_pass("resume the prefill weight ring");
    for (const auto& [type, segments] : segment_backings_) {
        for (const auto& segment : segments) segment->resume();
    }
    prefill_suspended_ = false;
}

void GPU_Weight_Buffer::reset_prefill_buffer() {
    auto& num_buffers = this->engine_config_.gpu_buffer_config.num_prefill_module_buffer;

    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->requirePrefillMappedLocked();
        // Between forwards only: a closed pass holds no slot and no skip.
        this->slots_.require_no_open_pass("reset the prefill weight ring");
        this->synchronizePendingReleasesLocked();

        // IMPORTANT: Only clear routed_expert buffers, not all buffers!
        // First, properly release the tensors in routed_expert
        if (this->buffers_.find("routed_expert") != this->buffers_.end()) {
            for (auto& module_map : this->buffers_["routed_expert"]) {
                for (auto& [name, tensor] : module_map) {
                    // Explicitly release tensor memory
                    tensor = torch::Tensor();
                }
                module_map.clear();
            }
            this->buffers_["routed_expert"].clear();
            this->segments_["routed_expert"].clear();
            this->segment_backings_["routed_expert"].clear();

            // Optional: Force memory cleanup for routed_expert tensors only
            if (torch::cuda::is_available()) {
                cudaDeviceSynchronize();
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }

        // Rebuild the ring at the prefill size.
        this->append_ring_slots_("routed_expert", num_buffers["routed_expert"]);

        // Every slot FREE (for ALL module types, not just routed_expert)
        for (auto& [module_type, num_buffer] : num_buffers) {
            this->slots_.reset_type(module_type, num_buffer);
        }

        // Log the buffer size of each type (keep original debug level)
        for (auto& [module_type, num_buffer] : num_buffers) {
            this->logger_->debug("Module type: {}, Number of buffer: {}",
                                 module_type, num_buffer);
        }
    }
}


// void GPU_Weight_Buffer::reset_decoding_buffer() {
// //     auto& num_buffers =
//         this->engine_config_.gpu_buffer_config
//             .num_decoding_module_buffer;  // {"attn": 1, "routed_expert": 160,
//                                           // "shared_expert": 1}
//     auto options =
//         torch::TensorOptions()
//             .dtype(this->engine_config_.basic_config.weight_dtype_torch)
//             .device(torch::kCUDA, this->engine_config_.basic_config.device)
//             .requires_grad(false)
//             .memory_format(torch::MemoryFormat::Contiguous);
//     {
//         std::lock_guard<std::mutex> lock(this->mutex_);
//         // reset the buffer size as the prefill buffer size.
//         this->buffers_["routed_expert"].clear();
//         this->buffers_["routed_expert"].resize(num_buffers["routed_expert"]);
//         for (auto& [buffer_name, buffer_shape] :
//              buffer_shapes["routed_expert"]) {
//             for (int64_t buffer_idx = 0;
//                  buffer_idx < num_buffers["routed_expert"]; buffer_idx++) {
//                 if (buffer_name.find("norm") == std::string::npos) {
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::zeros(buffer_shape, options);
//                 } else {
//                     auto options =
//                         torch::TensorOptions()
//                             .dtype(this->engine_config_.basic_config.weight_dtype_torch)
//                             .device(torch::kCUDA,
//                                     this->engine_config_.basic_config.device)
//                             .requires_grad(false)
//                             .memory_format(torch::MemoryFormat::Contiguous);
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::ones(buffer_shape, options);
//                 }
//             }
//         }
//         this->module_in_buffers_.clear();

//         // Set all buffer status to 0.
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->buffer_status_[module_type].clear();
//             this->buffer_status_[module_type].resize(num_buffer, 0);
//         }
//         // Log the buffer status and size of each buffer.
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->logger_->debug("Module type: {}, Number of buffer: {}",
//                                  module_type, num_buffer);
//             for (int64_t buffer_idx = 0; buffer_idx < num_buffer;
//                  buffer_idx++) {
//                 this->logger_->debug(
//                     "Buffer_idx: {}, Buffer status: {}", buffer_idx,
//                     this->buffer_status_[module_type][buffer_idx]);
//             }
//         }
//         this->logger_->debug("Decoding buffer reset complete.");
//     }
// }

// void GPU_Weight_Buffer::reset_decoding_buffer() {
// //     auto& num_buffers = this->engine_config_.gpu_buffer_config.num_decoding_module_buffer;
    
//     auto options = torch::TensorOptions()
//         .dtype(this->engine_config_.basic_config.weight_dtype_torch)
//         .device(torch::kCUDA, this->engine_config_.basic_config.device)
//         .requires_grad(false)
//         .memory_format(torch::MemoryFormat::Contiguous);
    
//     {
//         std::lock_guard<std::mutex> lock(this->mutex_);
        
//         // Step 1: Log initial memory state
//         size_t memory_before = 0;
//         if (torch::cuda::is_available()) {
//             // Using CUDA runtime API for memory info
//             size_t free_bytes, total_bytes;
//             cudaSetDevice(this->engine_config_.basic_config.device);
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             memory_before = total_bytes - free_bytes;
//             this->logger_->info("Decoding reset - Memory before: {} MB", 
//                               memory_before / (1024.0 * 1024.0));
//         }
        
//         // Step 2: Explicitly release ALL existing tensors in ALL buffer types
//         for (auto& [buffer_type, buffer_vector] : this->buffers_) {
//             for (auto& module_map : buffer_vector) {
//                 for (auto& [name, tensor] : module_map) {
//                     // Explicitly release each tensor
//                     tensor = torch::Tensor();
//                 }
//                 module_map.clear();
//             }
//             buffer_vector.clear();
            
//             // Force deallocation of vector memory
//             buffer_vector.shrink_to_fit();
//         }
        
//         // Step 3: Clear module mappings
//         this->module_in_buffers_.clear();
        
//         // Step 4: Force CUDA synchronization and aggressive memory cleanup
//         if (torch::cuda::is_available()) {
//             // CORRECT SYNTAX: Use cudaDeviceSynchronize() from CUDA runtime
//             cudaDeviceSynchronize();
            
//             // OR use AT namespace correctly:
//             // at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
//             // stream.synchronize();
            
//             // Force return memory to system
//             c10::cuda::CUDACachingAllocator::emptyCache();
            
//             // Log memory after clearing
//             size_t free_bytes, total_bytes;
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             size_t memory_after_clear = total_bytes - free_bytes;
//             this->logger_->info("Decoding reset - Memory after clearing: {} MB (freed: {} MB)", 
//                               memory_after_clear / (1024.0 * 1024.0),
//                               (memory_before - memory_after_clear) / (1024.0 * 1024.0));
//         }
        
//         // Step 5: Create new decoding buffers for routed_expert
//         this->buffers_["routed_expert"].reserve(num_buffers["routed_expert"]);
//         this->buffers_["routed_expert"].resize(num_buffers["routed_expert"]);
        
//         // Pre-calculate buffer names that need norm (for efficiency)
//         std::unordered_set<std::string> norm_buffers;
//         for (const auto& [buffer_name, buffer_shape] : buffer_shapes["routed_expert"]) {
//             if (buffer_name.find("norm") != std::string::npos) {
//                 norm_buffers.insert(buffer_name);
//             }
//         }
        
//         // Create tensors
//         for (auto& [buffer_name, buffer_shape] : buffer_shapes["routed_expert"]) {
//             bool is_norm = norm_buffers.count(buffer_name) > 0;
            
//             for (int64_t buffer_idx = 0; buffer_idx < num_buffers["routed_expert"]; buffer_idx++) {
//                 if (!is_norm) {
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::zeros(buffer_shape, options);
//                 } else {
//                     this->buffers_["routed_expert"][buffer_idx][buffer_name] =
//                         torch::ones(buffer_shape, options);
//                 }
//             }
//         }
        
//         // Step 6: Reset buffer status for ALL module types
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->buffer_status_[module_type].clear();
//             this->buffer_status_[module_type].shrink_to_fit();
//             this->buffer_status_[module_type].resize(num_buffer, 0);
//         }
        
//         // Step 7: Final memory check and logging
//         if (torch::cuda::is_available()) {
//             size_t free_bytes, total_bytes;
//             cudaMemGetInfo(&free_bytes, &total_bytes);
//             size_t memory_final = total_bytes - free_bytes;
//             this->logger_->info("Decoding reset - Memory after recreation: {} MB (net change: {} MB)", 
//                               memory_final / (1024.0 * 1024.0),
//                               (static_cast<int64_t>(memory_final) - static_cast<int64_t>(memory_before)) / (1024.0 * 1024.0));
//         }
        
//         // Log buffer status
//         for (auto& [module_type, num_buffer] : num_buffers) {
//             this->logger_->debug("Module type: {}, Number of buffer: {}",
//                                module_type, num_buffer);
//             for (int64_t buffer_idx = 0; buffer_idx < num_buffer; buffer_idx++) {
//                 this->logger_->debug("Buffer_idx: {}, Buffer status: {}", 
//                                    buffer_idx, this->buffer_status_[module_type][buffer_idx]);
//             }
//         }
        
//         this->logger_->debug("Decoding buffer reset complete.");
//     }
// }


void GPU_Weight_Buffer::reset_decoding_buffer() {
    auto& num_buffers = this->engine_config_.gpu_buffer_config.num_decoding_module_buffer;

    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->requirePrefillMappedLocked();
        // Between forwards only: a closed pass holds no slot and no skip.
        this->slots_.require_no_open_pass("reset the decoding weight ring");
        this->synchronizePendingReleasesLocked();

        // IMPORTANT: Only clear routed_expert buffers!
        if (this->buffers_.find("routed_expert") != this->buffers_.end()) {
            for (auto& module_map : this->buffers_["routed_expert"]) {
                for (auto& [name, tensor] : module_map) {
                    // Explicitly release tensor memory
                    tensor = torch::Tensor();
                }
                module_map.clear();
            }
            this->buffers_["routed_expert"].clear();
            this->segments_["routed_expert"].clear();
            this->segment_backings_["routed_expert"].clear();

            // Optional: Force memory cleanup
            if (torch::cuda::is_available()) {
                cudaDeviceSynchronize();
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }

        // Rebuild the ring at the decoding size.
        this->append_ring_slots_("routed_expert", num_buffers["routed_expert"]);

        // Every slot FREE
        for (auto& [module_type, num_buffer] : num_buffers) {
            this->slots_.reset_type(module_type, num_buffer);
        }

        // Log the buffer size of each type
        for (auto& [module_type, num_buffer] : num_buffers) {
            this->logger_->debug("Module type: {}, Number of buffer: {}",
                                 module_type, num_buffer);
        }

        this->logger_->debug("Decoding buffer reset complete.");
    }
}
