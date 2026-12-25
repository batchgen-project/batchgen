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

#pragma once

#include "spdlog/spdlog.h"
#include <memory>
#include <string>
#include <torch/extension.h>
#include <torch/torch.h>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../data_structures.h"
#include "../utils.h"

/*
        Instantiate by main process.
        Allocate pinned shared memory region for model parameters.
        Worker process open the shared memory object and register it with CUDA.
*/

struct tensor_meta {
    int64_t offset;
    std::vector<int64_t> tensor_shape;
    int64_t byte_size;
    std::string dtype;  // Per-tensor dtype: "bfloat16", "uint8", etc.

    // default constructor
    tensor_meta() : offset(0), tensor_shape({}), byte_size(0), dtype("") {};
    // constructor
    tensor_meta(int64_t offset, std::vector<int64_t> tensor_shape,
                int64_t byte_size, std::string dtype = "")
        : offset(offset), tensor_shape(tensor_shape), byte_size(byte_size), dtype(dtype) {};
};

class Parameter_Server {
   public:
    // log_level is the configured level this server logs at; it also drives
    // the shared-memory logger of the allocations it owns.
    Parameter_Server(const std::string& log_level, bool enable_hugetlbfs,
                     bool enable_thp = false);
    Parameter_Server(const std::string& log_level, bool enable_hugetlbfs,
                     bool enable_thp, const std::vector<int>& allowed_numa_nodes);
    ~Parameter_Server();
    void Init(std::string& shm_name, std::string& tensor_meta_shm_name,
              int64_t byte_size, std::string& model_weights_path,
              std::unordered_map<std::string,
                                 std::unordered_map<std::string, std::string>>&
                  state_dict_name_map,
              const std::vector<std::string>& weight_json_files = {},
              const std::vector<std::string>& unserved_tensor_names = {});
    std::unordered_map<std::string, torch::Tensor> get_skeleton_state_dict();
    // Load-time aliases only; the server retains storage ownership.
    std::unordered_map<std::string, torch::Tensor> get_fp8_state_dict(
        const std::unordered_map<std::string,
            std::unordered_map<std::string, std::string>>& name_map);
    int64_t byte_size();
    int weights_memfd_fd() const { return weights_memfd_fd_; }
    int tensor_meta_memfd_fd() const { return tensor_meta_memfd_fd_; }
    std::unordered_map<std::string,
                       std::unordered_map<std::string, tensor_meta>>
    module_weights_shm();

   private:
    /* Template */
    std::shared_ptr<spdlog::logger> logger;
    std::string log_level_;

    /* "attn_0" -> "o_proj" -> ptr */
    // Both names are labels in every mode, including hugetlbfs: the regions are
    // anonymous memfds, so no filesystem object carries them.
    std::string shm_name;
    std::string tensor_meta_shm_name;
    void* weight_ptr_ = nullptr;
    int64_t byte_size_ = 0;
    int64_t mapped_size_ = 0;
    std::unordered_map<std::string,
                       std::unordered_map<std::string, tensor_meta>>
        module_weights_storage_;
    std::unordered_map<std::string, torch::Tensor> skeleton_state_dict_;
    bool enable_hugetlbfs;
    bool enable_thp_ = false;
    std::vector<int> allowed_numa_nodes_;
    int weights_memfd_fd_ = -1;
    int tensor_meta_memfd_fd_ = -1;
    void _load_cus_format_file_to_host_mem(
        const std::string& model_weights_path,
        void* weight_ptr,
        int64_t buffer_bytes,
        std::unordered_map<std::string,std::unordered_map<std::string, std::string>>& state_dict_name_map,
        const std::vector<std::string>& weight_json_files,
        const std::vector<std::string>& unserved_tensor_names);
};
