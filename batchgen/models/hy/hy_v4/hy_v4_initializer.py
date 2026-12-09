"""HY4-A49B host initializer and phase layout planning."""

from pathlib import Path

import torch

from batchgen.config.config import EngineConfig, ModelConfig
from batchgen.parallel_declaration import (
    ModuleParallelism,
    PHASE_DECODE,
    PHASE_PREFILL,
    PhaseLayout,
    RESIDENCY_PARTIAL,
    RESIDENCY_RESIDENT,
    RESIDENCY_STREAMED,
    SCHEME_DP,
    SCHEME_EP,
    SCHEME_TP,
    ServerLayout,
    UnsupportedLayoutError,
    check_planned_server_layout,
    check_requested_group_sizes,
)

from .config import load_checkpoint_config, refuse_debug_num_layers
from .hy_v4_native import PublishedWeights, initialize_engine
from .hy_v4_parameter_server import HyV4ParameterServer
from .Parallel_Strategy_Manager import (
    HyV4ParallelStrategyManager,
    resolve_decode_expert_split,
)
from .weight_map import refuse_deferred_requests


_HY4_PREPACK_CHUNK_TOKENS = 131_072
_HY4_KERNEL_SCRATCH_BYTES = 2 * (1024 ** 3)  # cuBLAS / FA3 / DeepGEMM scratch + allocator rounding
_GIB = 1024 ** 3


def hy4_prefill_prefix_pool_workspace_bytes(
    rich,
    prefill_attn_tp: int,
    *,
    prefill_moe_ep: int = 32,
    max_chunk_tokens: int = _HY4_PREPACK_CHUNK_TOKENS,
) -> int:
    """Estimate prefill prefix-pool activation workspace from HY4 model constants.

    Computes the peak coexisting activation bytes per rank for a packed prefill
    chunk of ``max_chunk_tokens`` tokens under BF16 activations (FP32 SwiGLU
    gate), fused iHC, and balanced EP dispatch:
    4-channel iHC carrier + RMSNorm output + max(Layer-0 TP-sharded dense MLP,
    TP-sharded MLA + DSA indexer projections, balanced-EP routed + shared MoE),
    plus an empirical 2 GiB cuBLAS / FA3 / DeepGEMM / allocator headroom term
    rounded up to whole GiB.

    Scope & explicit assumptions:
    - On HY4-A49B at TP=8, EP=32, and 131,072 tokens this yields 16 GiB, which
      is empirically validated across all 4 standardized BCT suites on 4x8 H20.
    - Non-TP=8 outputs are analytical scaling estimates from the same formula.
    - Pathological single-rank MoE dispatch skew, eager-iHC FP32 fallback, and
      worst-case pooled DSA indexer key quantization at the full 8M key cap
      are outside the balanced-dispatch estimate.
    """
    bf16 = 2
    fp32 = 4
    tokens = int(max_chunk_tokens)
    tp = int(prefill_attn_tp)
    ep = max(1, int(prefill_moe_ep))
    hidden = int(rich.hidden_size)
    hc_mult = int(getattr(rich, "hc_mult", 4))
    intermediate_local = -(-int(rich.intermediate_size) // tp)
    heads_local = -(-int(rich.num_attention_heads) // tp)
    q_lora = int(getattr(rich, "q_lora_rank", 2048))
    kv_lora = int(getattr(rich, "kv_lora_rank", 512))
    qk_nope = int(getattr(rich, "qk_nope_head_dim", 192))
    qk_rope = int(getattr(rich, "qk_rope_head_dim", 64))
    v_dim = int(getattr(rich, "v_head_dim", 256))
    index_heads = int(getattr(rich, "index_n_heads", 32))
    index_dim = int(getattr(rich, "index_head_dim", 128))
    n_routed_experts = int(getattr(rich, "n_routed_experts", 256))
    num_experts_per_tok = int(getattr(rich, "num_experts_per_tok", 8))
    moe_intermediate = int(getattr(rich, "moe_intermediate_size", 2048))

    carrier_bytes = tokens * hc_mult * hidden * bf16
    normed_bytes = tokens * hidden * bf16
    # Dense MLP: gate (FP32) + up (BF16) coexist before mul_, then act + down_proj out (BF16).
    dense_mlp_bytes = max(
        tokens * intermediate_local * (fp32 + bf16),
        tokens * (intermediate_local + hidden) * bf16,
    )
    # MLA + DSA indexer: q_a/kv_a + Q/K/V/O/gate per local head + o_proj out + indexer Q/K.
    mla_attn_bytes = (
        tokens * (q_lora + kv_lora + qk_rope) * bf16
        + tokens * heads_local * (2 * (qk_nope + qk_rope) + 3 * v_dim) * bf16
        + tokens * hidden * bf16
        + tokens * (index_heads * index_dim + index_dim) * bf16
    )
    # Balanced-EP routed MoE + shared expert SwiGLU + router logits + output.
    local_routed_rows = -(-(tokens * num_experts_per_tok) // ep)
    moe_balanced_bytes = (
        tokens * n_routed_experts * fp32
        + local_routed_rows * hidden * bf16
        + local_routed_rows * moe_intermediate * (fp32 + bf16)
        + tokens * moe_intermediate * (fp32 + bf16)
        + tokens * hidden * bf16
    )
    live_peak = carrier_bytes + normed_bytes + max(
        dense_mlp_bytes, mla_attn_bytes, moe_balanced_bytes,
    )
    total = live_peak + _HY4_KERNEL_SCRATCH_BYTES
    return ((total + _GIB - 1) // _GIB) * _GIB


def _resolve_hy4_attention_tp(requested, world_size: int, num_heads: int, flag: str) -> int:
    if requested is None:
        return 1
    tp = int(requested)
    if tp < 1 or tp > 8 or world_size % tp != 0 or num_heads % tp != 0:
        raise UnsupportedLayoutError(
            f"HyV4Initializer.planner: {flag} {tp} must divide both "
            f"min(world_size={world_size}, 8) and num_attention_heads={num_heads}"
        )
    return tp


class _HyV4HostPlanner:
    """Project a layout and its tensor geometry without budgeting device memory."""

    def __init__(self, args, rich, parameter_server):
        self.config = EngineConfig()
        basic = self.config.Basic_Config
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

        prefill_attn_tp = _resolve_hy4_attention_tp(
            getattr(args, "prefill_attention_tp", None),
            basic.world_size,
            rich.num_attention_heads,
            "--prefill-attention-tp",
        )
        decode_attn_tp = _resolve_hy4_attention_tp(
            getattr(args, "decode_attention_tp", None),
            basic.world_size,
            rich.num_attention_heads,
            "--decode-attention-tp",
        )
        mode = getattr(args, "prefill_moe_mode", None)
        if mode is None:
            mode = "streamed"
        if mode == "resident_ep" and prefill_attn_tp == 1:
            raise UnsupportedLayoutError(
                "HyV4Initializer.planner: --prefill-moe-mode resident_ep (full-resident "
                "prefill) requires --prefill-attention-tp > 1 for HY4-A49B BF16 routed experts"
            )
        if mode not in ("streamed", "resident_ep"):
            raise UnsupportedLayoutError(
                f"HyV4Initializer.planner: --prefill-moe-mode {mode!r} is not implemented"
            )

        basic.prefill_moe_mode = mode
        basic.prefill_moe_ep = getattr(args, "prefill_moe_ep", None)
        # Serving fast path supports packed variable-length prefill when TP or
        # resident-EP is active; default DP-streamed keeps eager single-seq
        # micro-batch compatibility unless prepack is explicitly enabled.
        fast_prefill = (prefill_attn_tp > 1) or (mode == "resident_ep")
        if not fast_prefill and getattr(args, "enable_prefix_cache", False):
            raise UnsupportedLayoutError(
                "HyV4Initializer.planner: --enable-prefix-cache requires packed prefill "
                "(--prefill-attention-tp > 1 or --prefill-moe-mode resident_ep)"
            )
        self.config.Module_Batching_Config.MoE_prefill_micro_batch_size = 8 if fast_prefill else 1
        self.config.Module_Batching_Config.prefill_prepack_supported = fast_prefill
        if fast_prefill:
            self.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes = (
                hy4_prefill_prefix_pool_workspace_bytes(
                    rich, prefill_attn_tp, prefill_moe_ep=basic.world_size,
                )
            )
        basic.set_max_prompt_length(getattr(args, "max_prompt_length", None))
        basic.max_decoding_length = getattr(args, "max_decoding_length", None)
        basic.num_queries = getattr(args, "num_queries", None)

        ep = self.config.EP_Config
        ep.enable = True  # The decode layout uses world-EP, including a world of one.
        ep.enable_offloading = getattr(args, "enable_ep_with_offloading", False)
        ep.offloading_ratio = getattr(args, "ep_offloading_ratio", 0.0)
        shard_size, resident = resolve_decode_expert_split(rich, ep, basic.world_size)
        ep.num_local_expert_per_layer = resident

        prefill_attn_mod = (
            ModuleParallelism(SCHEME_TP, RESIDENCY_RESIDENT, group_size=prefill_attn_tp)
            if prefill_attn_tp > 1
            else ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED)
        )
        prefill_moe_mod = (
            ModuleParallelism(SCHEME_EP, RESIDENCY_RESIDENT, group_size=basic.world_size)
            if mode == "resident_ep"
            else ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED)
        )
        decode_attn_mod = (
            ModuleParallelism(SCHEME_TP, RESIDENCY_RESIDENT, group_size=decode_attn_tp)
            if decode_attn_tp > 1
            else ModuleParallelism(SCHEME_DP, RESIDENCY_RESIDENT)
        )
        decode_moe_mod = ModuleParallelism(
            SCHEME_EP,
            RESIDENCY_RESIDENT if resident == shard_size else RESIDENCY_PARTIAL,
            group_size=basic.world_size,
        )
        layout = ServerLayout(
            prefill=PhaseLayout(PHASE_PREFILL, prefill_attn_mod, prefill_moe_mod, basic.world_size),
            decode=PhaseLayout(PHASE_DECODE, decode_attn_mod, decode_moe_mod, basic.world_size),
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
        basic = self.config.Basic_Config
        experts_per_rank = max(1, rich.n_routed_experts // max(1, basic.world_size))
        local_expert = (basic.rank * experts_per_rank) % rich.n_routed_experts
        module_keys = {
            "attn": "attn_0",
            "routed_expert": f"routed_expert_{first_moe}_{local_expert}",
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
            or getattr(input_arguments, "distributed_weight_config", None) is not None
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
            prefill = basic.server_layout.prefill
            decode = basic.server_layout.decode
            # Double-buffer streamed modules for H2D/compute overlap (C8);
            # resident phases require zero streaming staging buffers.
            buffers.num_prefill_module_buffer = {
                "attn": 0 if prefill.attention.residency == RESIDENCY_RESIDENT else 2,
                "routed_expert": 0 if prefill.moe.residency == RESIDENCY_RESIDENT else 2,
                "shared_expert": 0 if prefill.moe.residency == RESIDENCY_RESIDENT else 2,
            }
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
