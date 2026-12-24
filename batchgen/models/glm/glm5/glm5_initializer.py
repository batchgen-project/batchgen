# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
# ---------------------------------------------------------------------------- #

"""GLM-5 initializer for BatchGen.

Standalone — no cross-model imports.

Key differences from DeepSeek V3 initializer:
- 78 layers, hidden_size=6144
- q_lora_rank=2048, qk_nope_head_dim=192, v_head_dim=256
- q_b_proj shape: [64*256, 2048] = [16384, 2048]
- kv_b_proj shape: [64*(192+256), 512] = [28672, 512]
- o_proj shape: [6144, 64*256] = [6144, 16384]
- compressed_kv_dim=576 (same as DeepSeek)
"""

import logging
import os

import torch

from batchgen.config.config import EngineConfig, ModelConfig
from batchgen.config.batchgen_model_config import BatchGenModelConfig
from batchgen.config.layer_truncation import apply_layer_truncation
from .config import assert_indexer_schedule_consistent
from .set_basic_config import set_basic_config
from .planner import GLM5Planner, glm5_server_layout
from batchgen.kv_cache.host_kv_mananger_config import build_host_kv_config
from batchgen.models.kv_profiles import ensure_default_kv_catalog

try:
    from batchgen.core_engine import batchgen as core_engine
except ImportError:
    from batchgen.runtime.native_loader import core_engine as loader_module
    core_engine = loader_module.batchgen


class GLM5Initializer:
    def __init__(self, input_arguments):
        ensure_default_kv_catalog()
        self.model_name = input_arguments.huggingface_ckpt_name
        # Local checkpoint dir holding config.json (pre-downloaded model files).
        # None for a bare HF id -> resolver falls back to rich defaults.
        self.checkpoint_path = input_arguments.get("cache_dir", None)

        # Single source of truth: the resolved internal config (GLM5Config /
        # GLM52Config, checkpoint-backed). This IS the config used to build the
        # model graph (loaded_model_config) — GLM-5 no longer uses an HF
        # transformers.PretrainedConfig, matching kimi and every other model.
        self.loaded_model_config = BatchGenModelConfig.resolve(
            self.model_name, self.checkpoint_path
        )
        self.loaded_model_config._name_or_path = self.model_name
        self.loaded_model_config.architectures = ["GlmMoeDsaForCausalLM"]
        # Effective layer count (--debug-num-layers) is resolved HERE, once,
        # before any consumer reads the rich config; it also slices the
        # per-layer indexer_types list, so the schedule consistency check
        # below validates the served prefix.
        apply_layer_truncation(
            self.loaded_model_config,
            getattr(input_arguments, "debug_num_layers", None),
        )
        # Fail loud at build if the DSA indexer schedule (freq/offset) disagrees
        # with the checkpoint's per-layer indexer_types (no-op for GLM-5).
        assert_indexer_schedule_consistent(self.loaded_model_config)
        # Server --enable-deepep: a runtime knob, not a checkpoint field. The
        # MoE modules read it off the rich config, so the decode MoE graph can
        # pick the DeepEP low-latency exchange without the worker knowing.
        # Absent/False keeps the NCCL all_gather + reduce_scatter default.
        self.loaded_model_config.enable_deepep = bool(
            getattr(input_arguments, "enable_deepep", False)
        )

        self.host_kv_cache_size = input_arguments.host_kv_cache_size
        self.host_kv_cache_byte_size = input_arguments.host_kv_cache_size * (1024**3)
        self.global_kv_cache_size_gb = input_arguments.global_host_kv_cache_size_gb

        self.local_rank = input_arguments.local_rank
        self.global_rank = input_arguments.global_rank
        self.world_size = input_arguments.world_size
        self.enable_hugetlbfs = os.environ.get("BATCHGEN_ENABLE_HUGETLBFS", "0") == "1"
        logging.info(f"Enable hugetlbfs: {self.enable_hugetlbfs}")

        self.model_config = self._parse_model_config()

        self.engine_config = EngineConfig()
        logging.info(f"device: {input_arguments.device}")
        self.engine_config = set_basic_config(self.engine_config, input_arguments)
        if self.engine_config.Basic_Config.gpu_arch == "sm120":
            from .fp8_backend import validate_sm120_runtime

            validate_sm120_runtime()
        self._default_engine_config()
        self.planner = GLM5Planner(
            model_name=input_arguments.huggingface_ckpt_name,
            model_config=self.loaded_model_config,
        )
        self.engine_config = self.planner.generate_config(
            self.engine_config, self.model_config.model_type
        )
        # The server layout is resolved here, before any model manager exists.
        self.engine_config.Basic_Config.server_layout = glm5_server_layout(
            self.engine_config, self.engine_config.Basic_Config.world_size
        )
        if self.global_rank == 0:
            logging.info(f"Engine config after planning: {self.engine_config}")

        self.shm_name = input_arguments.shm_name
        self.tensor_meta_shm_name = input_arguments.tensor_meta_shm_name

    def get_cuda_graph_adapter(self):
        """Return the GLM-5 CUDA-graph adapter (see HasCudaGraphAdapter protocol).

        The worker calls this when `--enable-cuda-graph` is set; the adapter
        owns mode selection, capture inputs, replay inputs, KV staging, and
        the eager reference for compare. Phase A returns the adapter but the
        worker does not call it yet — see Phase B (dual-path gate).
        """
        from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

        return Glm5CudaGraphAdapter(
            model_config=self.model_config,
            engine_config=self.engine_config,
            world_size=self.world_size,
            rank=self.global_rank,
        )

    def _default_engine_config(self):
        props = torch.cuda.get_device_properties(
            self.engine_config.Basic_Config.device
        )
        total_memory = props.total_memory / (1024**3)
        logging.info(f"Current device total memory: {total_memory} GB")

        # KV storage config
        max_prompt_length = self.engine_config.Basic_Config.get_max_prompt_length()
        self.engine_config.KV_Storage_Config.reserved_length = (
            max_prompt_length
            + self.engine_config.Basic_Config.max_decoding_length
        )
        self.engine_config.KV_Storage_Config.slot_byte_size = (
            self.engine_config.KV_Storage_Config.reserved_length
            * self.model_config.compressed_kv_dim  # 576
            * torch.finfo(self.engine_config.Basic_Config.kv_dtype_torch).bits // 8
        )
        self.engine_config.KV_Storage_Config.num_host_slots = (
            self.host_kv_cache_byte_size
            // self.engine_config.KV_Storage_Config.slot_byte_size
            // self.model_config.num_hidden_layers  # 78
        )
        self.engine_config.KV_Storage_Config.storage_byte_size = (
            self.host_kv_cache_byte_size
        )
        logging.info(
            f"Number of host kv slots: {self.engine_config.KV_Storage_Config.num_host_slots}"
        )

        self.engine_config.GPU_Buffer_Config.kv_buffer_num_tokens = (
            self.engine_config.Module_Batching_Config.attn_decoding_micro_batch_size
            * (
                self.engine_config.Basic_Config.max_decoding_length
                + max_prompt_length
            )
        )

        # GLM-5 module shapes
        # q_b_proj: [n_heads * (qk_nope + qk_rope), q_lora_rank] = [64*256, 2048] = [16384, 2048]
        # kv_b_proj: [n_heads * (qk_nope + v_head), kv_lora_rank] = [64*(192+256), 512] = [28672, 512]
        # o_proj: [hidden_size, n_heads * v_head_dim] = [6144, 64*256] = [6144, 16384]
        # q_a_layernorm and kv_a_layernorm are now loaded via the skeleton path
        # at model init (see glm5_parameter_server.py) — tiny BF16 RMSNorm
        # weights that don't benefit from the async copy-task. Listing them
        # here caused the copy-task bundle to allocate space but the actual
        # data never got written, leaving the live nn.Module at its ones_()
        # init and every attention Q/K RMSNorm silently wrong.
        self.engine_config.GPU_Buffer_Config.module_shapes = {
            "attn": {
                "q_a_proj.weight": [2048, 6144],
                "q_b_proj.weight": [16384, 2048],
                "kv_a_proj_with_mqa.weight": [576, 6144],
                "kv_b_proj.weight": [28672, 512],
                "o_proj.weight": [6144, 16384],
            },
            "routed_expert": {
                "gate_proj.weight": [2048, 6144],
                "up_proj.weight": [2048, 6144],
                "down_proj.weight": [6144, 2048],
            },
            "shared_expert": {
                "gate_proj.weight": [2048, 6144],
                "up_proj.weight": [2048, 6144],
                "down_proj.weight": [6144, 2048],
            },
        }

        # No per-tensor dtype overrides needed — attn bundle is all FP8 now
        # (norms moved to skeleton).
        self.engine_config.GPU_Buffer_Config.tensor_dtypes = {
            "attn": {},
        }

    def _parse_model_config(self):
        """Resolve the rich, checkpoint-backed config via the single decoupled
        resolver, then PROJECT it into the minimal engine ModelConfig.

        The rich config (GLM5Config / GLM52Config) is the single source of
        truth; the engine's minimal ModelConfig is duck-typed on the C++ side
        (core/utils.cpp parse_model_config reads model_type, num_hidden_layers,
        num_local_experts, num_attention_heads, num_key_value_heads, head_dim).

        Traps honored here:
        * head_dim <- rich.qk_head_dim (256), NOT rich.head_dim (64). The C++
          attention geometry expects the MLA qk head dim.
        * compressed_kv_dim and first_k_dense_replace are NOT declared fields of
          the minimal ModelConfig but ARE read downstream (this file @
          _default_engine_config, glm5_parameter_server). Set them as attributes
          so Init does not crash with AttributeError.
        """
        rich = self.loaded_model_config

        model_config = ModelConfig()
        model_config.model_type = rich.model_type
        model_config.num_hidden_layers = rich.num_hidden_layers
        model_config.num_local_experts = rich.num_local_experts
        model_config.num_attention_heads = rich.num_attention_heads
        model_config.num_key_value_heads = rich.num_key_value_heads
        # TRAP: engine head_dim is the MLA qk head dim (256), not rich.head_dim (64).
        model_config.head_dim = rich.qk_head_dim
        # Not declared on ModelConfig but read downstream — set as attributes.
        model_config.compressed_kv_dim = rich.compressed_kv_dim  # kv_lora_rank + qk_rope_head_dim
        model_config.first_k_dense_replace = rich.first_k_dense_replace
        return model_config

    def Init(self, weights_storage):
        try:
            torch.cuda.set_device(self.local_rank)
            if self.global_rank == 0:
                logging.info(f"Engine config: {self.engine_config}")
            self.core_engine = core_engine(
                self.engine_config, self.model_config, weights_storage
            )
            logging.info("Core engine created")

            self.core_engine.Init()
            logging.info("Core engine initialized")
        except Exception as e:
            logging.error(f"Error: {e}")
            raise e
        return (
            self.core_engine,
            self.engine_config,
            self.model_config,
            self.loaded_model_config,
        )
