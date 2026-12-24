# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
# ---------------------------------------------------------------------------- #

"""GLM-5 parameter server for BatchGen.

Handles checkpoint loading and tensor name mapping for zai-org/GLM-5-FP8.
Standalone — no cross-model imports.

Key differences from DeepSeek:
- 78 layers (vs 61), 256 experts, first_k_dense_replace=3
- kv_a_proj_with_mqa naming (same as DeepSeek)
- Indexer tensors (wk, wq_b, k_norm, weights_proj) — kept in skeleton (BF16/FP8 mixed)
- e_score_correction_bias in MoE gate
- MTP layer at index 78 (eh_proj, enorm, hnorm, shared_head.norm)
- byte_size: derived from the converted checkpoint metadata (see shm_reservation)
"""

import sys as _diag_sys
import time as _diag_time
def _diag(msg):
    print(f"[DIAG {_diag_time.time():.3f}] glm5_ps_import: {msg}", flush=True)
    _diag_sys.stdout.flush()

_diag("start")
import gc
import logging
import os
from multiprocessing import Process
_diag("stdlib done")

import torch
_diag("torch done")
from safetensors.torch import load_file
_diag("safetensors done")
from tqdm import tqdm, trange
_diag("tqdm done")

from .model import Glm5ForCausalLM
_diag("model (Glm5ForCausalLM) done")
from .shm_reservation import converted_checkpoint_byte_size
from batchgen.config.batchgen_model_config import BatchGenModelConfig
from batchgen.config.layer_truncation import (
    apply_layer_truncation,
    select_weight_files,
    weight_reservation_bytes,
)
from batchgen.eventlog.process import native_log_level
_diag("model_registry done")

try:
    from batchgen.core_engine import Parameter_Server
    _diag("core_engine (prebuilt) done")
except ImportError:
    _diag("core_engine ImportError -> native_loader")
    from batchgen.runtime.native_loader import core_engine
    Parameter_Server = core_engine.Parameter_Server
    _diag("native_loader done")


class GLM5_Parameter_Server:
    def __init__(self, huggingface_ckpt_name, cache_dir, converted_ckpt_dir, enable_hugetlbfs, enable_thp=False,
                 debug_num_layers=None, load_mtp_layer: bool = False,
                 allowed_numa_nodes=()):
        self.load_mtp_layer = load_mtp_layer
        self.cache_dir = cache_dir
        self.huggingface_ckpt_name = huggingface_ckpt_name
        self.converted_ckpt_dir = converted_ckpt_dir
        self.weight_copy_task = {}
        self.state_dict_name_map = {}
        self.enable_hugetlbfs = enable_hugetlbfs
        self.enable_thp = enable_thp
        self.allowed_numa_nodes = allowed_numa_nodes
        # Single resolved internal config (checkpoint-backed GLM5Config/GLM52Config).
        # Used both for metadata reads and to build the model graph — GLM-5 no
        # longer uses an HF transformers.PretrainedConfig.
        self.model_config = BatchGenModelConfig.resolve(huggingface_ckpt_name, cache_dir)
        # The host side serves the same layer prefix as the workers.
        apply_layer_truncation(self.model_config, debug_num_layers)
        self.hf_config = self.model_config
        self.hf_config._name_or_path = huggingface_ckpt_name

        free_memory, total_memory = torch.cuda.mem_get_info()
        logging.info(
            f"Python PM instantiation: GPU 0 free memory: "
            f"{free_memory / 1024**3:.1f} GB / {total_memory / 1024**3:.1f} GB"
        )

    def Init(self):
        free_memory, total_memory = torch.cuda.mem_get_info()
        logging.info(
            f"GPU 0 free mem pm start Init: {free_memory / 1024**3:.1f} GB / "
            f"{total_memory / 1024**3:.1f} GB"
        )

        from .weight_ue8m0 import (
            prepare_parameter_server_weights, require_parameter_server_ue8m0,
        )
        arch_major = torch.cuda.get_device_capability()[0]
        require_parameter_server_ue8m0(Parameter_Server, arch_major=arch_major)
        self._parse_state_dict(load_mtp_layer=self.load_mtp_layer)

        self.parameter_server = Parameter_Server(
            native_log_level(), self.enable_hugetlbfs, self.enable_thp,
            self.allowed_numa_nodes,
        )

        # Convert checkpoint files. A caller-provided converted_ckpt_dir is the
        # conversion's output directory, so a pre-converted checkpoint kept
        # outside the cache dir (for example on node-local storage) is honored;
        # None keeps the converter's <cache_dir>/converted_ckpt default.
        from batchgen.models.glm.glm5.converted_ckpt import resolve_converted_ckpt_dir

        self.converted_ckpt_dir = resolve_converted_ckpt_dir(
            self.cache_dir, self.converted_ckpt_dir
        )

        # Size the reservation from the converted metadata instead of a fixed
        # per-dtype constant.
        byte_size = converted_checkpoint_byte_size(self.converted_ckpt_dir)
        weight_files, unserved_tensors = select_weight_files(str(self.converted_ckpt_dir), self.model_config)
        byte_size = weight_reservation_bytes(byte_size, str(self.converted_ckpt_dir), weight_files)

        import uuid
        self.shm_name = "/shm_" + str(uuid.uuid4())
        self.tensor_meta_shm_name = "/shm_" + str(uuid.uuid4())
        logging.info(f"Model parameters shared memory name: {self.shm_name}")
        logging.info(f"Tensor meta shared memory name: {self.tensor_meta_shm_name}")
        logging.info(f"Byte size: {byte_size}")

        self.parameter_server.Init(
            self.shm_name,
            self.tensor_meta_shm_name,
            byte_size,
            self.converted_ckpt_dir,
            self.state_dict_name_map,
            weight_files,
            unserved_tensors,
        )
        prepare_parameter_server_weights(
            self.parameter_server, self.state_dict_name_map,
            arch_major=arch_major,
        )
        return self.shm_name, self.tensor_meta_shm_name

    def _parse_state_dict(self, load_mtp_layer: bool = False):
        """Build state_dict_name_map by walking model named_parameters.

        GLM-5 differences from DeepSeek:
        - Indexer tensors (self_attn.indexer.*) are EXCLUDED from the map
          (they go to skeleton). Indexer has wk, wq_b (FP8), k_norm, weights_proj.
        - Dense MLP layers (0-2) have mlp.gate_proj/up_proj/down_proj (no experts)
        - MoE layers (3-77) have mlp.gate, mlp.shared_experts, mlp.experts
        - MTP layer 78 has eh_proj, enorm, hnorm, shared_head.norm
        """
        self.hf_config._attn_implementation = "eager"
        model = Glm5ForCausalLM(self.hf_config, load_mtp_layer=load_mtp_layer).to('cpu')
        model.eval()

        self.weight_copy_task["attn"] = []
        self.weight_copy_task["routed_expert"] = []
        self.weight_copy_task["shared_expert"] = []

        # Fixed MTP norms/projection remain replicated skeleton tensors.
        # Attention and experts use exactly the target copy-task classification.
        num_layers = len(model.weight_layers)
        first_k_dense = self.model_config.first_k_dense_replace  # 3

        for layer_idx in trange(num_layers, desc="Parsing state_dict"):
            # Attention parameters (EXCLUDING indexer — indexer goes to skeleton;
            # EXCLUDING q_a_layernorm/kv_a_layernorm — tiny BF16 RMSNorm weights,
            # route them through skeleton too. If they stay in state_dict_name_map
            # they get stripped from the skeleton loader AND never actually
            # written into the live module at prefill time, so the module keeps
            # its `ones_()` init and every attention layer's Q/K norm is wrong.
            # q_a_layernorm is [2048] bf16 = 4KB/layer, kv_a_layernorm is [512]
            # bf16 = 1KB/layer → ~400KB total, trivial to hold in skeleton.)
            for name, _ in model.weight_layers[layer_idx].self_attn.named_parameters():
                if name.startswith("indexer."):
                    continue
                if name in ("q_a_layernorm.weight", "kv_a_layernorm.weight"):
                    continue
                tensor_full_name = f"model.layers.{layer_idx}.self_attn.{name}"
                self.state_dict_name_map[tensor_full_name] = {
                    "module_key": f"attn_{layer_idx}",
                    "tensor_key": name,
                }
            self.weight_copy_task["attn"].append(f"attn_{layer_idx}")

            # MoE layers (layer_idx >= first_k_dense)
            if layer_idx >= first_k_dense:
                # Shared experts — use static param names (experts are placeholders)
                _shared_expert_param_names = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]
                for name in _shared_expert_param_names:
                    tensor_full_name = f"model.layers.{layer_idx}.mlp.shared_experts.{name}"
                    self.state_dict_name_map[tensor_full_name] = {
                        "module_key": f"shared_expert_{layer_idx}",
                        "tensor_key": name,
                    }
                self.weight_copy_task["shared_expert"].append(
                    f"shared_expert_{layer_idx}"
                )

                # Routed experts — use static param names (experts are placeholders)
                _expert_param_names = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]
                num_experts = self.model_config.num_local_experts  # 256
                for expert_idx in range(num_experts):
                    module_key = f"routed_expert_{layer_idx}_{expert_idx}"
                    for name in _expert_param_names:
                        tensor_full_name = (
                            f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{name}"
                        )
                        self.state_dict_name_map[tensor_full_name] = {
                            "module_key": module_key,
                            "tensor_key": name,
                        }
                    self.weight_copy_task["routed_expert"].append(module_key)

        del model
        gc.collect()
        torch.cuda.empty_cache()
