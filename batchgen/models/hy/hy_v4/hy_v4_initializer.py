"""HY4-A49B host initializer and phase layout planning."""

from pathlib import Path

import torch

from batchgen.config.config import EngineConfig, ModelConfig
from batchgen.parallel_declaration import (
    PHASE_DECODE,
    PHASE_PREFILL,
    RESIDENCY_PARTIAL,
    UnsupportedLayoutError,
    check_planned_server_layout,
    check_requested_group_sizes,
    replicated_prefill_world_ep_decode_layout,
)

from .config import load_checkpoint_config, refuse_debug_num_layers
from .hy_v4_native import PublishedWeights, initialize_engine
from .hy_v4_parameter_server import HyV4ParameterServer
from .Parallel_Strategy_Manager import (
    HyV4ParallelStrategyManager,
    resolve_decode_expert_split,
)
from .weight_map import refuse_deferred_requests


class _HyV4HostPlanner:
    """Project a layout and its tensor geometry without budgeting device memory."""

    def __init__(self, args, rich, parameter_server):
        self.config = EngineConfig()
        basic = self.config.Basic_Config
        mode = getattr(args, "prefill_moe_mode", None)
        if mode == "resident_ep":
            raise UnsupportedLayoutError(
                "HyV4Initializer.planner: --prefill-moe-mode resident_ep (full-resident "
                "prefill) is unavailable for HY4-A49B BF16 routed experts"
            )
        if mode not in (None, "streamed"):
            raise UnsupportedLayoutError(
                f"HyV4Initializer.planner: --prefill-moe-mode {mode!r} is not implemented"
            )
        kv_dtype = getattr(args, "kv_dtype", "bfloat16")
        if kv_dtype not in ("bf16", "bfloat16"):
            raise NotImplementedError(
                f"HyV4Initializer.planner: kv_dtype={kv_dtype!r} is not implemented"
            )

        basic.device = "cpu"
        basic.device_torch = torch.device("cpu")
        basic.weight_dtype = basic.kv_dtype = basic.activation_dtype = basic.attention_dtype = "bfloat16"
        basic.weight_dtype_torch = basic.kv_dtype_torch = basic.activation_dtype_torch = torch.bfloat16
        basic.world_size = getattr(args, "world_size", 1)
        basic.rank = getattr(args, "rank", getattr(args, "global_rank", 0))
        basic.prefill_moe_mode = "streamed"
        basic.prefill_moe_ep = getattr(args, "prefill_moe_ep", None)
        # The padded eager caller splits a wave into single-sequence forwards.
        self.config.Module_Batching_Config.MoE_prefill_micro_batch_size = 1
        # The eager reference layout is padded, never prepacked; the worker
        # reads this declaration and serves prefill through the micro-batch
        # path (the wrapper's require_eager_layout stays as the backstop).
        self.config.Module_Batching_Config.prefill_prepack_supported = False
        basic.set_max_prompt_length(getattr(args, "max_prompt_length", None))
        basic.max_decoding_length = getattr(args, "max_decoding_length", None)
        basic.num_queries = getattr(args, "num_queries", None)

        ep = self.config.EP_Config
        ep.enable = True  # The decode layout uses world-EP, including a world of one.
        ep.enable_offloading = getattr(args, "enable_ep_with_offloading", False)
        ep.offloading_ratio = getattr(args, "ep_offloading_ratio", 0.0)
        shard_size, resident = resolve_decode_expert_split(rich, ep, basic.world_size)
        ep.num_local_expert_per_layer = resident

        layout = replicated_prefill_world_ep_decode_layout(
            basic.world_size, decode_moe_fully_resident=resident == shard_size,
        )
        check_planned_server_layout(HyV4ParallelStrategyManager, layout, basic.world_size)
        check_requested_group_sizes(
            HyV4ParallelStrategyManager.__name__,
            layout,
            {
                (PHASE_PREFILL, "attention"): getattr(args, "prefill_attention_tp", None),
                (PHASE_PREFILL, "moe"): basic.prefill_moe_ep,
                (PHASE_DECODE, "attention"): getattr(args, "decode_attention_tp", None),
                (PHASE_DECODE, "moe"): getattr(args, "decode_moe_ep", None),
            },
        )
        basic.server_layout = layout
        self._project_tensor_geometry(rich, parameter_server)

    def _project_tensor_geometry(self, rich, parameter_server):
        # The parameter server checks every parameter against the HY4 meta
        # graph. Read the module shapes from its existing lease representation.
        first_moe = rich.first_k_dense_replace
        module_keys = {
            "attn": "attn_0",
            "routed_expert": f"routed_expert_{first_moe}_0",
            "shared_expert": f"shared_expert_{first_moe}",
        }
        self.config.Basic_Config.module_types = list(module_keys)
        buffers = self.config.GPU_Buffer_Config
        buffers.module_shapes = {
            module: {
                name: list(tensor.shape)
                for name, tensor in parameter_server.get_weights(key).items()
            }
            for module, key in module_keys.items()
        }
        buffers.weight_dtypes = dict.fromkeys(module_keys, torch.bfloat16)
        buffers.tensor_dtypes = {"attn": {"learnable_sink_param": torch.float32}}

        # MLA stores one compressed key record per token per layer.
        # Page counts, storage and auxiliary KV allocation belong to device setup.
        for kv in (self.config.Host_Paged_KV_Config, self.config.Device_Paged_KV_Config):
            kv.num_layers = rich.num_hidden_layers
            kv.num_k_heads = 1
            kv.k_head_dim = rich.compressed_kv_dim
            kv.kv_dtype = self.config.Basic_Config.kv_dtype


class HyV4Initializer:
    """Load the checkpoint and plan the host-side engine inputs."""

    def __init__(self, input_arguments):
        refuse_debug_num_layers(getattr(input_arguments, "debug_num_layers", None))
        refuse_deferred_requests(getattr(input_arguments, "requested_weight_keys", None))
        checkpoint_dir = getattr(input_arguments, "cache_dir", None)
        if not checkpoint_dir:
            raise NotImplementedError(
                "HyV4Initializer.__init__ requires a local checkpoint directory "
                "in cache_dir. Refusing by name."
            )
        self.checkpoint_path = Path(checkpoint_dir)
        if not self.checkpoint_path.is_dir():
            raise FileNotFoundError(f"HY4 checkpoint directory does not exist: {self.checkpoint_path}")

        self.skeleton_state_dict = getattr(input_arguments, "skeleton_state_dict", None)
        self._uses_publication = (
            self.skeleton_state_dict is not None
            or getattr(input_arguments, "shm_name", None) is not None
        )
        if self._uses_publication and not self.skeleton_state_dict:
            raise ValueError("HyV4Initializer: native publication requires skeleton_state_dict")
        self.model_name = input_arguments.huggingface_ckpt_name
        self.loaded_model_config = load_checkpoint_config(
            self.checkpoint_path, publication=self._uses_publication,
            requested_layers=getattr(input_arguments, "num_hidden_layers", None),
        )
        self.loaded_model_config._name_or_path = self.model_name
        self.model_config = self._parse_model_config()
        self.device = getattr(input_arguments, "device", getattr(input_arguments, "local_rank", 0))
        self._input_arguments = input_arguments
        if not self._uses_publication:
            server = HyV4ParameterServer(self.checkpoint_path, self.loaded_model_config)
            self.skeleton = server.skeleton
            self.skeleton_state_dict = server.skeleton_state_dict
            self._plan_host(server)

    def _plan_host(self, weights):
        self.planner = _HyV4HostPlanner(self._input_arguments, self.loaded_model_config, weights)
        self.parameter_server = weights
        self.loaded_model_config.parameter_server = weights

    def _parse_model_config(self):
        rich = self.loaded_model_config
        model_config = ModelConfig()
        model_config.model_type = rich.model_type
        model_config.num_hidden_layers = rich.num_hidden_layers
        model_config.num_local_experts = rich.num_local_experts
        model_config.num_attention_heads = rich.num_attention_heads
        model_config.num_key_value_heads = rich.num_key_value_heads
        model_config.hidden_size = rich.hidden_size
        model_config.intermediate_size = rich.intermediate_size
        model_config.head_dim = rich.qk_head_dim
        model_config.compressed_kv_dim = rich.compressed_kv_dim
        model_config.index_head_dim = rich.index_head_dim
        model_config.index_topk = rich.index_topk
        model_config.first_k_dense_replace = rich.first_k_dense_replace
        return model_config

    def get_server_layout(self):
        return self.engine_config.Basic_Config.server_layout

    @property
    def engine_config(self):
        return self._default_engine_config()

    def _default_engine_config(self):
        return self.planner.config

    def get_cuda_graph_adapter(self):
        return None

    def Init(self, weights_storage):
        """Build the native engine around the worker-owned, initialized storage."""
        core_engine = None
        if self._uses_publication and weights_storage is None:
            raise ValueError("HyV4Initializer.Init: native publication requires weights_storage")
        if weights_storage is not None:
            if not torch.cuda.is_available():
                raise NotImplementedError(
                    "HyV4Initializer.Init: CUDA is unavailable for native initialization"
                )
            if not self._uses_publication:
                raise ValueError(
                    "HyV4Initializer.Init: weights_storage requires published skeleton_state_dict"
                )
            self._plan_host(PublishedWeights(weights_storage, self.skeleton_state_dict))
            torch.cuda.set_device(self.device)
            config = self.engine_config
            basic = config.Basic_Config
            basic.device = self.device
            basic.device_torch = torch.device("cuda", self.device)
            buffers = config.GPU_Buffer_Config
            # One slot per streamed type is the minimum for serialized lease
            # consumption. The decode phase only streams offloaded experts.
            buffers.num_prefill_module_buffer = dict.fromkeys(basic.module_types, 1)
            decode = basic.server_layout.decode
            buffers.num_decoding_module_buffer = {
                "routed_expert": int(decode.moe.residency == RESIDENCY_PARTIAL),
            }
            core_engine = initialize_engine(config, self.model_config, weights_storage)
        return (
            core_engine,
            self.engine_config,
            self.model_config,
            self.loaded_model_config,
        )
