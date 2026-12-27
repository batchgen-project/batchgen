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

#include "spdlog/spdlog.h"
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <filesystem>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <torch/extension.h>
#include <torch/torch.h>
#include <unordered_map>
#include <vector>
// #include <numa.h>

#include "DtoH_Engine/DtoH_Engine.h"
#include "GPU_KV_Buffer/GPU_KV_Buffer.h"
#include "GPU_Weight_Buffer/GPU_Weight_Buffer.h"
#include "HtoD_Engine/HtoD_Engine.h"
#include "KV_Storage/KV_Storage.h"
#include "batchgen.h"
#include "Parameter_Server/Parameter_Server.h"
#include "Parameter_Server/posix_shm.h"
#include "Weights_Storage/Weights_Storage.h"
#include "data_structures.h"
#include "utils.h"

namespace py = pybind11;
// namespace fs = std::filesystem;

// weight_storage = WeightStorage()

// core_engine = CoreEngine(weight_storage)


// CoreEngine(weight_storage){
//     this->weight_storage_ = weight_storage;
//     this->h2d_engine_ = HtoDEngine(weight_storage_);
// }
// BatchGen::BatchGen(py::object engine_config, py::object model_config)
//     : engine_config_(parse_engine_config(engine_config)),
//       model_config_(parse_model_config(model_config)),
//       weights_storage_(engine_config_, model_config_),
//       gpu_weight_buffer_(engine_config_, model_config_),
//       gpu_kv_buffer_(engine_config_, model_config_),
//       d2h_engine_(engine_config_),
//       kv_storage_(engine_config_, model_config_, d2h_engine_),
//       h2d_engine_(engine_config_, model_config_, weights_storage_, kv_storage_,
//                   gpu_weight_buffer_, gpu_kv_buffer_),
//       hetero_attn_(engine_config_, model_config_, kv_storage_, gpu_kv_buffer_,
//                    h2d_engine_, d2h_engine_) {
//     this->logger = init_logger(
//         this->engine_config_.basic_config.log_level,
//         "BatchGen" + std::to_string(this->engine_config_.basic_config.device));
//     if (!this->logger) {
//         throw std::runtime_error("Logger initialization failed.");
//     }
// }
// BatchGen.cpp

BatchGen::BatchGen(py::object engine_config, py::object model_config, Weights_Storage& weights_storage)
    : 
      // 1. Parse Configs first
      engine_config_(parse_engine_config(engine_config)),
      model_config_(parse_model_config(model_config)),
      
      // 2. Store the pointer to weights (so you can access it later if needed)
      weights_storage_(weights_storage),

      // 3. Initialize Direct Objects (Order matches Header file)
      gpu_weight_buffer_(engine_config_, model_config_),
      
      gpu_kv_buffer_(engine_config_, model_config_),
      
      d2h_engine_(engine_config_),
      
      // Pass the *initialized* d2h_engine_ to kv_storage
      kv_storage_(engine_config_, model_config_, d2h_engine_),

      // 4. The Complex One: H2D Engine
      // We pass the ARGUMENT 'weights_storage' directly here.
      // We pass the MEMBERS (kv_storage_, etc.) which are already initialized above.
      h2d_engine_(engine_config_, model_config_, 
                  weights_storage, // <--- Passing the argument reference
                  kv_storage_, 
                  gpu_weight_buffer_, 
                  gpu_kv_buffer_),

      // 5. Hetero Attn
      hetero_attn_(engine_config_, model_config_, 
                   kv_storage_, 
                   gpu_kv_buffer_, 
                   h2d_engine_, 
                   d2h_engine_) 
{
    // Body: Just logging setup now
    this->logger = init_logger(
        this->engine_config_.basic_config.log_level,
        "BatchGen_" + std::to_string(this->engine_config_.basic_config.device));
    this->logger->info("BatchGen Instantiated.");
}

BatchGen::~BatchGen() { this->Terminate(); }

// void BatchGen::Init(std::string& shm_name, std::string& tensor_meta_shm_name,
//                     int64_t byte_size,
//                     std::unordered_map<std::string, std::vector<std::string>>&
//                        weights_copy_tasks
//     ) 
// {
//     this->logger->info("BatchGen Init.");
//     this->logger->info("model type: {}", this->model_config_.model_type);


//     this->shm_name_ = shm_name;
//     this->tensor_meta_shm_name_ = tensor_meta_shm_name;
//     auto weights_map = deserialize_from_shared_memory(tensor_meta_shm_name);

//     this->logger->info("weights_map deserialized.");
//     this->logger->info("shm_name: {}", shm_name);
//     this->logger->info("byte_size: {}", byte_size);
//     this->weights_storage_.Init(shm_name, byte_size, weights_map);
//     this->logger->info("weights_storage initialized.");
//     // this->weights_storage_.Init(this->parameter_server_.attr("byte_size").cast<int64_t>(),
//     // this->parameter_server_.attr("module_weights_shm").cast<std::unordered_map<std::string,
//     // std::unordered_map<std::string, tensor_meta>>());
//     this->gpu_kv_buffer_.Init();
//     this->gpu_weight_buffer_.Init();
//     this->kv_storage_.Init();
//     this->h2d_engine_.Init(weights_copy_tasks);
//     this->d2h_engine_.Init();

//     // this->hetero_attn_.Init();
//     this->register_signal_handler();
//     this->logger->info("BatchGen Initialized.");
// };

void BatchGen::init_weight_storage(std::string& shm_name, std::string& tensor_meta_shm_name,
                    int64_t byte_size, bool enable_hugetlbfs,
                    bool enable_thp, int memfd_creator_pid, int memfd_fd,
                    int tensor_meta_memfd_fd)
{
    this->logger->info("BatchGen Init Weight Storage.");
    this->logger->info("model type: {}", this->model_config_.model_type);
    this->shm_name_ = shm_name;
    this->tensor_meta_shm_name_ = tensor_meta_shm_name;
    this->logger->info("shm_name: {}", shm_name);
    this->logger->info("byte_size: {}", byte_size);
    this->weights_storage_.Init(shm_name, byte_size, tensor_meta_shm_name,
                                enable_hugetlbfs, enable_thp, memfd_creator_pid,
                                memfd_fd, tensor_meta_memfd_fd);
    this->logger->info("weights_storage initialized.");
}



void BatchGen::Init() 
{
    this->logger->info("BatchGen Init.");
    this->logger->info("model type: {}", this->model_config_.model_type);


    // this->shm_name_ = shm_name;
    // this->tensor_meta_shm_name_ = tensor_meta_shm_name;
    // auto weights_map = deserialize_from_shared_memory(tensor_meta_shm_name);

    // this->logger->info("weights_map deserialized.");
    // this->logger->info("shm_name: {}", shm_name);
    // this->logger->info("byte_size: {}", byte_size);
    // this->weights_storage_.Init(shm_name, byte_size, weights_map, enable_hugetlbfs);
    // this->logger->info("weights_storage initialized.");
    
    // this->gpu_kv_buffer_.Init();
    this->gpu_weight_buffer_.Init();
    this->kv_storage_.Init();
    this->h2d_engine_.Init();
    this->d2h_engine_.Init();

    // this->hetero_attn_.Init();
    // Worker SIGINT/SIGTERM ownership belongs to Python's
    // install_worker_signal_handlers (batchgen/server/process_utils.py);
    // BatchGen::Init must not overwrite those handlers.
    this->logger->info("BatchGen Initialized.");
};

void BatchGen::Terminate() {
    this->h2d_engine_.Terminate();
    this->d2h_engine_.Terminate();
    
    // Now managed by the parameter server.
    // shm_unlink(this->shm_name_.c_str());
    // shm_unlink(this->tensor_meta_shm_name_.c_str());
};

// std::unordered_map<std::string, torch::Tensor>
// BatchGen::get_skeleton_state_dict(){
// 	/* Get the skeleton state dict. */
// 	return this->weights_storage_.get_skeleton_state_dict();
// };

void BatchGen::set_batching_plan(
    std::vector<std::vector<int64_t>> batching_plan) {
    /* Set the batching */
};

void BatchGen::set_phase(std::string phase) {
    this->phase_ = phase;
    if (phase == "decode") {
        // this->gpu_kv_buffer_.init_kv_buffer();
        this->gpu_weight_buffer_.resize_buffer();
    }
}

void BatchGen::kv_offload(int64_t layer_idx, std::vector<int64_t> query_idx,
                         torch::Tensor key_states, torch::Tensor value_states,torch::Tensor attention_mask) {
    /* Offload the kv to the kv storage. */
    // check if key_states contains any NaN values
    // if (key_states.isnan().any().item<bool>()) {
    //     // check which sequence contains NaN values
    //     for(int i = 0; i < key_states.size(0); i++){
    //         if(key_states[i].isnan().any().item<bool>()){
    //             this->logger->error("key_states contains NaN values at index {}", i);
    //         }
    //     }
    //     this->logger->error("key_states contains NaN values");
    //     // throw std::runtime_error("key_states contains NaN values");
    // }
    this->kv_storage_.offload(layer_idx, query_idx, key_states, value_states, attention_mask);
};

// void BatchGen::add_weight_storage(
// 	const std::string& module_key,
// 	const std::string& tensor_key,
// 	int64_t tensor_ptr,
// 	const std::vector<int64_t>& tensor_shape,
// 	int64_t byte_size)
// {
// 	/* Add the weights to the weights storage. */
// 	void* ptr = reinterpret_cast<void*>(tensor_ptr);
// 	this->weights_storage_.add_module_to_storage(
// 		module_key,
// 		tensor_key,
// 		ptr,
// 		tensor_shape,
// 		byte_size
// 	);
// };

// std::unordered_map<std::string, torch::Tensor> BatchGen::get_weights(
//     std::string module_key) {
//     /* Get the weights from the weights storage. */
//     return *this->gpu_weight_buffer_.get_weights(module_key);  // blocking.
// };

std::unordered_map<std::string, torch::Tensor> BatchGen::get_weights(
    const std::string& module_name) {
    CUDA_CHECK(cudaSetDevice(this->engine_config_.basic_config.device));
    try {
        return this->gpu_weight_buffer_.get_weights(module_name);  // blocking.
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(error.what()) + " Producer: " +
                                 this->h2d_engine_.describe_producer());
    }
};

void BatchGen::free_weights_buffer(const std::string& module_name) {
    /* Free the weights buffer. */
    this->gpu_weight_buffer_.releaseBuffer(module_name);
};

void BatchGen::free_weights_buffer_async(const std::string& module_name) {
    this->free_weights_buffers_async({module_name});
};

void BatchGen::free_weights_buffers_async(
    const std::vector<std::string>& module_names) {
    CUDA_CHECK(cudaSetDevice(this->engine_config_.basic_config.device));
    const cudaStream_t consumer_stream = at::cuda::getCurrentCUDAStream(
        this->engine_config_.basic_config.device).stream();
    this->gpu_weight_buffer_.releaseBuffersAsync(
        module_names, consumer_stream);
};

torch::Tensor BatchGen::attn(py::object torch_module, int64_t layer_idx,
                            torch::Tensor& hidden_states,
                            torch::Tensor& attention_mask,
                            torch::Tensor& position_ids,
                            std::vector<std::vector<int64_t>> cur_batch) {
    return this->hetero_attn_.attn(torch_module, layer_idx, hidden_states,
                                   attention_mask, position_ids, cur_batch);
}

void BatchGen::submit_to_KV_queue(std::vector<int64_t> micro_batch,
                                 int64_t micro_batch_idx, int64_t layer_idx,
                                 int64_t byte_size) {
    this->h2d_engine_.submit_to_KV_queue(micro_batch, micro_batch_idx,
                                         layer_idx, byte_size);
};

void BatchGen::prefill_complete_sync() {
    this->d2h_engine_.wait_until_queue_B_empty();
};

void BatchGen::clear_kv_storage() { this->kv_storage_.clear_kv_storage(); };

void BatchGen::clear_kv_copy_queue() {
    this->h2d_engine_.clear_kv_copy_queue();
};

void BatchGen::reset_weight_stream_profile(bool enabled) {
    this->h2d_engine_.reset_weight_stream_profile(enabled);
    this->gpu_weight_buffer_.reset_weight_stream_profile(enabled);
}

py::dict BatchGen::get_weight_stream_profile() {
    py::dict result;
    result["h2d"] = this->h2d_engine_.get_weight_stream_profile();
    result["consumer_wait"] =
        this->gpu_weight_buffer_.get_weight_stream_profile();
    return result;
}

py::dict BatchGen::skip_weight_modules(
    const std::vector<std::string>& module_names) {
    const auto counts = this->gpu_weight_buffer_.skip_modules(module_names);
    py::dict result;
    result["freed_present"] = counts.freed_present;
    result["release_on_landing"] = counts.release_on_landing;
    result["pending"] = counts.pending;
    return result;
}

py::dict BatchGen::weight_stream_status() {
    return this->h2d_engine_.weight_stream_status();
}

int64_t BatchGen::begin_weight_pass(bool produce_only) {
    const int64_t pass = this->gpu_weight_buffer_.begin_pass(produce_only);
    if (pass != 0) {
        this->h2d_engine_.wake_producer();
    }
    return pass;
}

py::dict BatchGen::end_weight_pass(int64_t pass_id) {
    WeightSlotTable::PassSummary summary;
    {
        // The wait can take as long as the producer needs to finish the
        // pass; other Python threads must keep running meanwhile.
        py::gil_scoped_release release;
        CUDA_CHECK(cudaSetDevice(this->engine_config_.basic_config.device));
        try {
            this->gpu_weight_buffer_.wait_pass_drained(pass_id);
            if (pass_id != 0) {
                this->h2d_engine_.require_no_daemon_lease_for_pass(pass_id);
            }
            summary = this->gpu_weight_buffer_.end_pass(pass_id);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string(error.what()) +
                                     " Producer: " +
                                     this->h2d_engine_.describe_producer());
        }
    }
    py::dict copied;
    py::dict skipped;
    py::dict released_on_landing;
    for (const auto& [module_type, counts] : summary.by_type) {
        copied[module_type.c_str()] = counts.copied;
        skipped[module_type.c_str()] = counts.skipped;
        released_on_landing[module_type.c_str()] = counts.released_on_landing;
    }
    py::dict result;
    result["pass"] = pass_id;
    result["copied"] = copied;
    result["skipped"] = skipped;
    result["released_on_landing"] = released_on_landing;
    result["carried"] = summary.carried;
    return result;
}

py::dict BatchGen::cancel_weight_pass(int64_t pass_id) {
    const auto counts = this->gpu_weight_buffer_.cancel_pass(pass_id);
    py::dict result;
    result["pass"] = pass_id;
    result["freed_present"] = counts.freed_present;
    result["release_on_landing"] = counts.release_on_landing;
    result["pending"] = counts.pending;
    return result;
}

py::dict BatchGen::abort_weight_passes() {
    HtoD_Engine::WeightPassAbort aborted;
    {
        // Synchronizes the device; other Python threads keep running.
        py::gil_scoped_release release;
        aborted = this->h2d_engine_.abort_weight_passes();
    }
    py::dict freed;
    for (int state = 0; state < kWeightSlotStateCount; ++state) {
        freed[weight_slot_state_name(static_cast<WeightSlotState>(state))] =
            aborted.slots.freed[state];
    }
    py::dict result;
    result["passes"] = aborted.slots.passes;
    result["pending_skips"] = aborted.slots.pending_skips;
    result["freed"] = freed;
    result["daemon_leases"] = aborted.daemon_leases;
    result["schedule_lost"] = aborted.schedule_lost;
    return result;
}

void BatchGen::suspend_prefill_buffer() {
    this->gpu_weight_buffer_.suspend_prefill_buffer();
}

void BatchGen::resume_prefill_buffer() {
    this->gpu_weight_buffer_.resume_prefill_buffer();
}

void BatchGen::reset_prefill_buffer() {
    this->gpu_weight_buffer_.reset_prefill_buffer();
};

void BatchGen::clear_kv_buffer() { this->gpu_kv_buffer_.clear_kv_buffer(); };
void BatchGen::create_fake_kv_storage() {
    this->kv_storage_.create_fake_kv_storage();
};

// std::unordered_map<std::string, torch::Tensor> BatchGen::get_tensor(
//     std::string module_key)
// {
//     return this->weights_storage_.get_tensor(module_key);
// }
py::dict BatchGen::get_tensor(std::string module_key)
{
    return this->weights_storage_.get_tensor(module_key);
}

void BatchGen::replica_cross_enable() {
    this->h2d_engine_.replica_cross_enable();
}

std::vector<std::tuple<int64_t, std::string, std::string, bool>>
BatchGen::replica_cross_wait_staged(int64_t flat_frame, int64_t expected,
                                    int64_t timeout_ms) {
    auto staged = this->h2d_engine_.replica_cross_wait_staged(
        static_cast<uint64_t>(flat_frame), static_cast<size_t>(expected),
        timeout_ms);
    std::vector<std::tuple<int64_t, std::string, std::string, bool>> out;
    out.reserve(staged.size());
    for (auto& [record_index, module_type, module, source] : staged) {
        out.emplace_back(static_cast<int64_t>(record_index),
                         std::move(module_type), std::move(module), source);
    }
    return out;
}

py::dict BatchGen::replica_cross_slot_views(int64_t flat_frame,
                                            int64_t record_index) {
    auto views = this->h2d_engine_.replica_cross_slot_views(
        static_cast<uint64_t>(flat_frame),
        static_cast<uint32_t>(record_index));
    py::dict out;
    for (auto& [tensor_name, tensor] : views) {
        out[py::str(tensor_name)] = tensor;
    }
    return out;
}

void BatchGen::replica_cross_complete(int64_t flat_frame,
                                      int64_t record_index) {
    this->h2d_engine_.replica_cross_complete(
        static_cast<uint64_t>(flat_frame),
        static_cast<uint32_t>(record_index));
}

void BatchGen::replica_cross_source_done(int64_t flat_frame,
                                         int64_t record_index) {
    this->h2d_engine_.replica_cross_source_done(
        static_cast<uint64_t>(flat_frame),
        static_cast<uint32_t>(record_index));
}

void BatchGen::replica_cross_frame_done(int64_t flat_frame) {
    this->h2d_engine_.replica_cross_frame_done(
        static_cast<uint64_t>(flat_frame));
}

void BatchGen::start_h2d_worker() {
    this->h2d_engine_.Start();
}

void BatchGen::install_replica_plan(
    int64_t member_index, int64_t group_size, uint64_t layers_per_pass,
    uint32_t records_per_frame,
    const std::vector<std::tuple<std::string, std::string, int64_t, int64_t,
                                 int64_t, int64_t>>& modules,
    torch::Tensor control_block,
    const std::unordered_map<std::string, std::vector<int64_t>>& peer_fds,
    const std::unordered_map<std::string, std::vector<int64_t>>& peer_bytes,
    const std::unordered_map<
        std::string,
        std::vector<std::tuple<int64_t, int64_t, int64_t>>>& fields) {
    std::vector<HtoD_Engine::ReplicaModuleInstall> installs;
    installs.reserve(modules.size());
    for (const auto& [module_type, module, kind, owner, layer_position,
                      record_index] : modules) {
        HtoD_Engine::ReplicaModuleInstall install;
        install.module_type = module_type;
        install.module = module;
        install.kind = static_cast<uint8_t>(kind);
        install.owner_member = static_cast<int32_t>(owner);
        install.layer_position = static_cast<uint32_t>(layer_position);
        install.record_index = static_cast<uint32_t>(record_index);
        installs.push_back(std::move(install));
    }
    this->h2d_engine_.install_replica_plan(
        member_index, group_size, layers_per_pass, records_per_frame,
        installs, std::move(control_block),
        peer_fds, peer_bytes, fields);
}

std::pair<int64_t, int64_t> BatchGen::ring_segment_export_fd(
    const std::string& module_type) {
    const auto [fd, bytes] =
        this->gpu_weight_buffer_.ring_segment_export_fd(module_type);
    return {static_cast<int64_t>(fd), bytes};
}

void BatchGen::uninstall_replica_plan() {
    this->h2d_engine_.uninstall_replica_plan();
}

std::vector<torch::Tensor> BatchGen::ring_segments(
    const std::string& module_type) {
    return this->gpu_weight_buffer_.ring_segments(module_type);
}

std::vector<std::tuple<int64_t, int64_t, int64_t>>
BatchGen::ring_field_layout(const std::string& module_type) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> out;
    for (const auto& range :
         this->gpu_weight_buffer_.ring_field_layout(module_type)) {
        out.emplace_back(range.offset, range.stride, range.nbytes);
    }
    return out;
}


void BatchGen::save_compressed_kv(){
    this->kv_storage_.save_compressed_kv();
}


void BatchGen::set_weight_copy_queue(
    std::unordered_map<std::string, std::vector<std::string>>&
        weight_copy_tasks) {
    // Installs the buffer's task set and the producer queues together.
    this->h2d_engine_.set_weight_copy_queue(weight_copy_tasks);
}

void BatchGen::set_module_copy_plan(
    const std::string& module_type,
    const std::vector<std::tuple<std::string, std::string, int64_t, int64_t,
                                 int64_t, int64_t>>& entries) {
    std::vector<HtoD_Engine::CopyPlanEntry> plan;
    plan.reserve(entries.size());
    for (const auto& [dst, src, base, rows, stride, row_len] : entries) {
        plan.push_back({dst, src, base, rows, stride, row_len});
    }
    this->h2d_engine_.set_module_copy_plan(module_type, plan);
}

void BatchGen::reset_decoding_buffer() {
    this->gpu_weight_buffer_.reset_decoding_buffer();
}

void BatchGen::stop_h2d_worker() {
    this->h2d_engine_.stop_h2d_worker();
}

void BatchGen::set_host_paged_kv_worker_view(py::object worker_view) {
    if (worker_view.is_none()) {
        throw std::invalid_argument(
            "host_paged_kv_worker_view must not be None");
    }
    host_paged_kv_worker_view_ = std::move(worker_view);
}

py::object BatchGen::host_paged_kv_worker_view() const {
    return host_paged_kv_worker_view_;
}

void BatchGen::set_gpu_paged_kv_manager(py::object manager) {
    if (manager.is_none()) {
        throw std::invalid_argument(
            "gpu_paged_kv_manager must not be None");
    }
    gpu_paged_kv_manager_ = std::move(manager);
}

py::object BatchGen::gpu_paged_kv_manager() const {
    return gpu_paged_kv_manager_;
}



#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

char* append_unsigned(char* cursor, unsigned long long value) {
    char digits[32];
    int count = 0;
    do {
        digits[count++] = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value != 0);
    while (count > 0) {
        *cursor++ = digits[--count];
    }
    return cursor;
}

void write_signal_record(int signum, siginfo_t* info) {
    char message[256];
    char* cursor = message;
    const char prefix[] = "[BATCHGEN_SIGNAL] signal=";
    std::memcpy(cursor, prefix, sizeof(prefix) - 1);
    cursor += sizeof(prefix) - 1;
    cursor = append_unsigned(cursor, static_cast<unsigned>(signum));
    const char sender[] = " sender_pid=";
    std::memcpy(cursor, sender, sizeof(sender) - 1);
    cursor += sizeof(sender) - 1;
    cursor = append_unsigned(
        cursor, info == nullptr ? 0 : static_cast<unsigned>(info->si_pid));
    const char uid[] = " sender_uid=";
    std::memcpy(cursor, uid, sizeof(uid) - 1);
    cursor += sizeof(uid) - 1;
    cursor = append_unsigned(
        cursor, info == nullptr ? 0 : static_cast<unsigned>(info->si_uid));
    const char code[] = " si_code=";
    std::memcpy(cursor, code, sizeof(code) - 1);
    cursor += sizeof(code) - 1;
    const int si_code = info == nullptr ? 0 : info->si_code;
    if (si_code < 0) {
        *cursor++ = '-';
        cursor = append_unsigned(
            cursor, static_cast<unsigned long long>(-(long long)si_code));
    } else {
        cursor = append_unsigned(cursor, static_cast<unsigned>(si_code));
    }
    const char target[] = " target_pid=";
    std::memcpy(cursor, target, sizeof(target) - 1);
    cursor += sizeof(target) - 1;
    cursor = append_unsigned(cursor, static_cast<unsigned>(getpid()));
    *cursor++ = '\n';
    // Only write when stderr is a regular file: pipes/FIFOs/sockets can block
    // when full, and toggling O_NONBLOCK on a shared open file description
    // races with sibling processes.
    struct stat stderr_stat {};
    if (fstat(STDERR_FILENO, &stderr_stat) == 0 && S_ISREG(stderr_stat.st_mode)) {
        const ssize_t ignored =
            write(STDERR_FILENO, message, static_cast<size_t>(cursor - message));
        (void)ignored;
    }
}

void signalHandler(int signum, siginfo_t* info, void*) {
    write_signal_record(signum, info);
    _exit(128 + signum);
}

}  // namespace

void BatchGen::register_signal_handler() {
    struct sigaction action {};
    action.sa_sigaction = signalHandler;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
}
