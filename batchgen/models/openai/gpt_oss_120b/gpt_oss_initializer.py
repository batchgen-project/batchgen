# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""GPT-OSS-120B initializer for BatchGen.

Handles model initialization, weight loading, and MXFP4 dequantization.
"""

import logging
import os
from typing import Tuple, Optional

import torch
import torch.nn as nn

from batchgen.config.config import EngineConfig, ModelConfig
from batchgen.config.layer_truncation import apply_layer_truncation
from batchgen.config.model_registry import load_config
from .configuration_gpt_oss import GptOssConfig
from .planner import GptOssPlanner, gpt_oss_server_layout
from .gpt_oss_parameter_server import GptOss_Parameter_Server

try:
    from batchgen.core_engine import batchgen as core_engine
except ImportError:
    from batchgen.runtime.native_loader import core_engine as loader_module
    core_engine = loader_module.batchgen


def mxfp4_dequantize_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize MXFP4 packed weights.

    Args:
        packed: Packed FP4 values as uint8 [out_features, in_features//2]
        scales: Scale factors as uint8 [out_features, in_features//32]
        dtype: Output dtype (default: bfloat16)

    Returns:
        Dequantized weight tensor [out_features, in_features]
    """
    # Import the MXFP4 dequantization function
    from batchgen.ops.quantization.mxfp4 import mxfp4_dequantize
    return mxfp4_dequantize(packed, scales, dtype)


class GptOssInitializer:
    """Initialize GPT-OSS-120B model for BatchGen inference.

    Handles:
    - Model configuration parsing
    - Engine configuration
    - Weight loading with MXFP4 dequantization
    - KV cache configuration for single H20 GPU
    """

    def __init__(self, input_arguments):
        self.loaded_model_config = GptOssConfig()
        self.loaded_model_config._name_or_path = input_arguments.huggingface_ckpt_name
        self.loaded_model_config.architectures = ["GptOss"]
        # Effective layer count (--debug-num-layers) is resolved HERE, once,
        # before any consumer reads the rich config.
        apply_layer_truncation(
            self.loaded_model_config,
            getattr(input_arguments, "debug_num_layers", None),
        )

        self.host_kv_cache_size = input_arguments.host_kv_cache_size
        self.host_kv_cache_byte_size = input_arguments.host_kv_cache_size * (1024**3)
        self.global_kv_cache_size_gb = input_arguments.global_host_kv_cache_size_gb

        self.local_rank = input_arguments.local_rank
        self.global_rank = input_arguments.global_rank
        self.world_size = input_arguments.world_size
        self.enable_hugetlbfs = os.environ.get("BATCHGEN_ENABLE_HUGETLBFS", "0") == "1"
        logging.info(f"Enable hugetlbfs: {self.enable_hugetlbfs}")

        # Cache directory for checkpoint conversion
        self.cache_dir = getattr(input_arguments, 'cache_dir', None)
        self.converted_ckpt_dir = getattr(input_arguments, 'converted_ckpt_dir', None)

        self.model_config = self._parse_model_config()

        self.engine_config = EngineConfig()
        logging.info(f"device: {input_arguments.device}")
        self.engine_config = self._set_basic_config(self.engine_config, input_arguments)
        self._default_engine_config()
        # Both the planner and the layout consume the rank-local expert split.
        ep = self.engine_config.EP_Config
        ep.enable_offloading = getattr(input_arguments, "enable_ep_with_offloading", False)
        ep.offloading_ratio = getattr(input_arguments, "ep_offloading_ratio", 0.0)
        self.planner = GptOssPlanner()
        self.engine_config = self.planner.generate_config(
            self.engine_config, self.model_config.model_type
        )
        # The server layout is resolved here, before any model manager exists.
        self.engine_config.Basic_Config.server_layout = gpt_oss_server_layout(
            self.engine_config,
            self.engine_config.Basic_Config.world_size,
            self.model_config.num_local_experts,
        )
        if self.global_rank == 0:
            logging.info(f"Engine config after planning: {self.engine_config}")

        self.shm_name = input_arguments.shm_name
        self.tensor_meta_shm_name = input_arguments.tensor_meta_shm_name

        # Initialize parameter server for weight loading
        self.parameter_server: Optional[GptOss_Parameter_Server] = None

    def _set_basic_config(self, engine_config: EngineConfig, args) -> EngineConfig:
        """Set basic engine configuration from arguments."""
        engine_config.Basic_Config.device = args.device
        engine_config.Basic_Config.device_torch = torch.device(args.device)
        engine_config.Basic_Config.padding_length = args.padding_length
        engine_config.Basic_Config.max_decoding_length = args.max_decoding_length

        # GPT-OSS uses BF16 for attention (not quantized)
        engine_config.Basic_Config.kv_dtype = "bfloat16"
        engine_config.Basic_Config.kv_dtype_torch = torch.bfloat16

        # Fallback weight_dtype for modules not in weight_dtypes map
        # GPT-OSS attention uses BF16, experts use uint8 (set in _default_engine_config)
        engine_config.Basic_Config.weight_dtype = "bfloat16"
        engine_config.Basic_Config.weight_dtype_torch = torch.bfloat16
        engine_config.Basic_Config.activation_dtype = "bfloat16"
        engine_config.Basic_Config.activation_dtype_torch = torch.bfloat16

        # CRITICAL: Required for planner to calculate expert distribution
        engine_config.Basic_Config.world_size = args.world_size
        engine_config.Basic_Config.rank = args.rank
        engine_config.Basic_Config.num_queries = getattr(args, 'num_queries', 1)
        engine_config.Basic_Config.module_types = ["attn", "routed_expert"]
        engine_config.Basic_Config.num_threads = 0
        gpu_arch = getattr(args, 'gpu_arch', None) or 'hopper'
        if gpu_arch.lower() not in ['hopper', 'ampere', 'blackwell']:
            raise ValueError(
                "Currently gpu_arch must be 'hopper', 'ampere', or 'blackwell'"
            )
        engine_config.Basic_Config.gpu_arch = gpu_arch.lower()

        return engine_config

    def _default_engine_config(self):
        """Configure default engine settings for GPT-OSS on H20."""
        props = torch.cuda.get_device_properties(
            self.engine_config.Basic_Config.device
        )
        total_memory = props.total_memory / (1024**3)
        logging.info(f"Current device total memory: {total_memory} GB")

        # KV cache configuration for GQA (8 KV heads, head_dim=64)
        # KV dim per layer = 2 * num_kv_heads * head_dim = 2 * 8 * 64 = 1024
        kv_dim = 2 * self.model_config.num_key_value_heads * self.model_config.head_dim

        self.engine_config.KV_Storage_Config.reserved_length = (
            self.engine_config.Basic_Config.padding_length
            + self.engine_config.Basic_Config.max_decoding_length
        )
        self.engine_config.KV_Storage_Config.slot_byte_size = (
            self.engine_config.KV_Storage_Config.reserved_length
            * kv_dim
            * torch.finfo(self.engine_config.Basic_Config.kv_dtype_torch).bits // 8
        )
        self.engine_config.KV_Storage_Config.num_host_slots = (
            self.host_kv_cache_byte_size
            // self.engine_config.KV_Storage_Config.slot_byte_size
            // self.model_config.num_hidden_layers
        )
        self.engine_config.KV_Storage_Config.storage_byte_size = (
            self.host_kv_cache_byte_size
        )
        logging.info(
            f"Number of host kv slots: {self.engine_config.KV_Storage_Config.num_host_slots}"
        )

        # GPU buffer configuration
        self.engine_config.GPU_Buffer_Config.kv_buffer_num_tokens = (
            self.engine_config.Module_Batching_Config.attn_decoding_micro_batch_size
            * (
                self.engine_config.Basic_Config.max_decoding_length
                + self.engine_config.Basic_Config.padding_length
            )
        )

        # Module shapes for GPT-OSS (attention in BF16, experts in MXFP4)
        # MXFP4 packing: 2 FP4 values per uint8 byte
        # Scales: 1 scale per 32 FP4 elements
        hidden_size = self.model_config.hidden_size  # 2880
        intermediate_size = self.model_config.intermediate_size  # 2880
        packed_hidden = hidden_size // 2  # 1440 (packed dimension)
        scales_hidden = hidden_size // 32  # 90 (scales dimension)
        packed_intermediate = intermediate_size // 2  # 1440
        scales_intermediate = intermediate_size // 32  # 90

        self.engine_config.GPU_Buffer_Config.module_shapes = {
            "attn": {
                # GQA: 64 query heads, 8 KV heads, head_dim=64
                # Attention weights are in BF16, not MXFP4
                "qkv_proj.weight": [5120, 2880],  # Packed QKV: [Q=4096 + K=512 + V=512, hidden]
                "qkv_proj.bias": [5120],          # Packed QKV bias
                "o_proj.weight": [2880, 4096],  # [hidden, 64*64]
                "o_proj.bias": [2880],          # [hidden]
                # Learned attention sinks (per query head)
                "sinks": [64],                  # [num_attention_heads]
            },
            "routed_expert": {
                # MXFP4 quantized: packed weights (uint8) + scales (uint8)
                # gate_proj: [intermediate_size, hidden_size] -> packed [intermediate, hidden//2]
                "gate_proj.weight": [intermediate_size, packed_hidden],
                "gate_proj.weight_scales": [intermediate_size, scales_hidden],
                "gate_proj.bias": [intermediate_size],
                # up_proj: [intermediate_size, hidden_size] -> packed
                "up_proj.weight": [intermediate_size, packed_hidden],
                "up_proj.weight_scales": [intermediate_size, scales_hidden],
                "up_proj.bias": [intermediate_size],
                # down_proj: [hidden_size, intermediate_size] -> packed [hidden, intermediate//2]
                "down_proj.weight": [hidden_size, packed_intermediate],
                "down_proj.weight_scales": [hidden_size, scales_intermediate],
                "down_proj.bias": [hidden_size],
            },
        }

        # Per-module weight dtypes for mixed-dtype model
        # Attention: BF16 (not quantized)
        # MoE experts: uint8 (MXFP4 packed)
        self.engine_config.GPU_Buffer_Config.weight_dtypes = {
            "attn": torch.bfloat16,
            "routed_expert": torch.uint8,
        }

        # Per-tensor dtype overrides for mixed-dtype tensors within a module
        # routed_expert has uint8 weights/scales but BF16 biases
        self.engine_config.GPU_Buffer_Config.tensor_dtypes = {
            "routed_expert": {
                "gate_proj.bias": torch.bfloat16,
                "up_proj.bias": torch.bfloat16,
                "down_proj.bias": torch.bfloat16,
            },
        }

    def _parse_model_config(self) -> ModelConfig:
        """Project the rich GPT-OSS config into the minimal engine ModelConfig.

        Every value comes from ``self.loaded_model_config`` (GptOssConfig
        defaults, layer-truncation applied): the layer count in particular
        must be the ONE resolved value, not a literal, so --debug-num-layers
        reaches the engine, KV sizing and the planner.
        """
        rich = self.loaded_model_config
        model_config = ModelConfig()

        model_config.model_type = rich.model_type
        model_config.num_hidden_layers = rich.num_hidden_layers
        model_config.num_local_experts = rich.num_local_experts
        model_config.num_attention_heads = rich.num_attention_heads
        model_config.num_key_value_heads = rich.num_key_value_heads
        model_config.head_dim = rich.head_dim
        model_config.hidden_size = rich.hidden_size
        model_config.intermediate_size = rich.intermediate_size
        model_config.num_experts_per_tok = rich.num_experts_per_tok
        model_config.sliding_window = rich.sliding_window

        return model_config

    def _create_parameter_server(self) -> GptOss_Parameter_Server:
        """Create and initialize the parameter server for MXFP4 weight loading.

        Returns:
            Initialized parameter server with weights loaded
        """
        logging.info("Creating GPT-OSS parameter server for MXFP4 weight loading")

        parameter_server = GptOss_Parameter_Server(
            huggingface_ckpt_name=self.loaded_model_config._name_or_path,
            cache_dir=self.cache_dir,
            converted_ckpt_dir=self.converted_ckpt_dir,
            enable_hugetlbfs=self.enable_hugetlbfs,
        )
        parameter_server.Init()

        logging.info("Parameter server initialized")
        return parameter_server

    def Init(self, weights_storage=None) -> Tuple:
        """Initialize the core engine and load weights.

        Args:
            weights_storage: Storage for model weights. If None, creates parameter
                           server internally to provide weights.

        Returns:
            Tuple of (core_engine, engine_config, model_config, loaded_model_config)
        """
        try:
            torch.cuda.set_device(self.local_rank)
            if self.global_rank == 0:
                logging.info(f"Engine config: {self.engine_config}")

            # Create parameter server if weights_storage not provided
            if weights_storage is None:
                self.parameter_server = self._create_parameter_server()
                weights_storage = self.parameter_server.weights_storage

            self.core_engine = core_engine(
                self.engine_config, self.model_config, weights_storage
            )

            logging.info("Core engine created")
            logging.info(f"_name_or_path: {self.loaded_model_config._name_or_path}")

            # GPT-OSS-120B: ~55GB MXFP4 weights
            if "gpt-oss-120b" in self.loaded_model_config._name_or_path.lower():
                param_byte_size = 55 * 1024 * 1024 * 1024  # ~55GB for MXFP4
            else:
                raise ValueError("Unknown huggingface model card for GPT-OSS-120B")

            self.core_engine.Init()
            logging.info("Core engine initialized")

        except Exception as e:
            logging.error(f"Error during initialization: {e}")
            raise e

        return (
            self.core_engine,
            self.engine_config,
            self.model_config,
            self.loaded_model_config,
        )

    def get_cuda_graph_adapter(self):
        """Return the GPT-OSS-120B decode CUDA-graph adapter."""
        from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import (
            GptOssCudaGraphAdapter,
        )

        return GptOssCudaGraphAdapter(
            model_config=self.model_config,
            engine_config=self.engine_config,
            world_size=self.world_size,
            rank=self.global_rank,
        )
