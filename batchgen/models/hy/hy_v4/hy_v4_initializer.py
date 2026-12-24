"""HY4-A49B host initializer and phase layout planning."""

from pathlib import Path

import torch

from batchgen.hardware.machine_family import (
    FAMILY_SIGNATURES,
    MachineFamily,
    classify_machine_family,
    detect_device_facts,
)
from batchgen.config.config import EngineConfig, ModelConfig
from batchgen.contracts.parallel_declaration import (
    PHASE_DECODE,
    PHASE_PREFILL,
    RESIDENCY_PARTIAL,
    RESIDENCY_RESIDENT,
    RESIDENCY_STREAMED,
    SCHEME_DP,
    SCHEME_EP,
    SCHEME_TP,
    ModuleParallelism,
    PhaseLayout,
    ServerLayout,
    UnsupportedLayoutError,
    check_planned_server_layout,
    check_requested_group_sizes,
)

from .config import load_checkpoint_config, refuse_debug_num_layers
from .fp8_moe import (
    block_weight_bytes,
    expert_layout,
    graph_scratch_layout,
    layout_bytes,
    quant_bytes,
    workspace_bytes,
)
from .fused_ops import _router_split_k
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

    FP8 uses the grouped kernel's fixed allocation layout and counts both
    quantized activation operands. Weight stacks live across calls and are
    already excluded from the worker's free-memory measurement.

    The BF16 branch computes the activation bytes per rank for a packed prefill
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
    if getattr(rich, "quantization", "bf16") == "fp8":
        if n_routed_experts % ep:
            raise ValueError("HY4 FP8 expert count must divide the EP world evenly")
        local_experts = n_routed_experts // ep
        # Each resident-EP gather is bounded by the collective's global chunk.
        routed_tokens = tokens if ep == 1 else min(32768, ep * ((tokens + tp - 1) // tp))
        route_bytes = routed_tokens * num_experts_per_tok * (fp32 + 4)
        routed = workspace_bytes(routed_tokens, local_experts, num_experts_per_tok,
                                 hidden, moe_intermediate)
        # Router partials are released before grouped dispatch. The top-k
        # outputs stay live until the weighted scatter finishes.
        router = routed_tokens * n_routed_experts * _router_split_k(hidden) * fp32
        local_rows = (tokens + tp - 1) // tp
        comm = 0 if ep == 1 else (local_rows + routed_tokens // ep + routed_tokens) * hidden * bf16
        route_peak = comm + route_bytes + max(router, routed + routed_tokens * hidden * bf16)
        shared_inter = moe_intermediate if ep == 1 else moe_intermediate // tp
        # The routed result stays live through the shared BF16 expert.
        shared_peak = tokens * (hidden * bf16 + shared_inter * (2 * bf16 + 3 * fp32))
        moe = max(route_peak, shared_peak, tokens * hidden * 3 * bf16)
        linear = max(quant_bytes(tokens, hidden),
                     quant_bytes(tokens, heads_local * v_dim))
        # Pooled DSA gathers up to the worker's 8M-key dispatch limit. At
        # quantization the BF16 keys, FP8 keys and per-key F32 scales coexist.
        max_context = int(rich.max_position_embeddings)
        pool_keys = min(8 * 1024 * 1024, tokens * max_context)
        selection = tokens * rich.index_topk * 4
        key_gather = pool_keys * (index_dim * (bf16 + 1) + fp32)
        score_width = (min(pool_keys, max_context) + 255) // 256 * 256
        score_rows = min(tokens, max(256, min(4096, (32 * 1024 * 1024) // score_width)))
        scoring = pool_keys * (index_dim + fp32) + selection + score_rows * score_width * fp32
        indexer = max(key_gather, scoring)
        attention = mla_attn_bytes + max(indexer, selection + linear)
        post_gates = tokens * hc_mult * fp32
        return carrier_bytes + post_gates + normed_bytes + max(dense_mlp_bytes, attention, moe + selection)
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


def _non_fp8_decode_bytes(cfg, tp):
    """Remaining released tensors after counting FP8 blocks and scales."""
    h, q, k = cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank
    heads = cfg.num_attention_heads // tp
    layers, dense = cfg.num_hidden_layers, cfg.first_k_dense_replace
    routed = layers - dense
    # Embedding is replicated. The vocabulary head pads each shard to 64 rows.
    vocab_rows = (cfg.vocab_size + 64 * tp - 1) // (64 * tp) * 64
    embedding_head = h * (cfg.vocab_size + vocab_rows)
    norms = h * (2 * layers + 1)
    mlp = 3 * h * (
        dense * cfg.intermediate_size + routed * cfg.n_shared_experts * cfg.moe_intermediate_size
    ) // tp
    router = routed * cfg.n_routed_experts
    # Q/KV down projections and their norms replicate. Up projections shard by head.
    mla = h * (q + cfg.compressed_kv_dim) + q + k + heads * (
        q * cfg.qk_head_dim + k * (cfg.qk_nope_head_dim + cfg.v_head_dim)
    )
    gate_output = dense * 2 * heads * cfg.v_head_dim * h
    full = cfg.indexer_types.count("full")
    index = cfg.index_head_dim * (q * cfg.index_n_heads + h) + h * cfg.index_n_heads
    bf16 = embedding_head + norms + mlp + router * h + layers * mla + gate_output + full * index
    # The FP8 release stores both indexer LayerNorm vectors in BF16.
    bf16 += full * 2 * cfg.index_head_dim
    fp32 = router + layers * heads
    hc = cfg.hc_mult
    carrier = 2 * hc * (hc * h + 1) + 2
    head = hc * (hc * h + 1) + 1
    return 2 * bf16 + 4 * fp32, 4 * (2 * layers * carrier + head)


_SM120_FAMILIES = tuple(
    sig.family for sig in FAMILY_SIGNATURES if (12, 0) in sig.compute_capabilities
)


class _HyV4HostPlanner:
    """Resolve phase layouts and account for per-rank weight residency."""

    def __init__(self, args, rich, parameter_server, *, device_facts=None):
        self.config = EngineConfig()
        basic = self.config.Basic_Config
        family = getattr(args, "machine_family", None)
        if family is not None:
            family = MachineFamily(family)
        if device_facts is not None:
            detected = classify_machine_family(device_facts)
            if family is not None and family != detected:
                raise UnsupportedLayoutError(f"HY4 requested {family} but detected {detected}")
            family = detected
        if getattr(args, "gpu_arch", None) == "sm120":
            if family is not None and family not in _SM120_FAMILIES:
                raise UnsupportedLayoutError(f"HY4 sm120 conflicts with machine family {family}")
            if family is None:
                if len(_SM120_FAMILIES) != 1:
                    raise UnsupportedLayoutError("HY4 requires a unique SM120 machine family")
                family = _SM120_FAMILIES[0]
        if family is not None and family not in HyV4ParallelStrategyManager.SUPPORTED_FAMILIES:
            raise UnsupportedLayoutError(f"HY4 unsupported machine family {family}")
        basic.machine_family = family
        sm120 = family in _SM120_FAMILIES
        basic.gpu_arch = "sm120" if sm120 else "hopper"
        if sm120 and rich.quantization != "fp8":
            raise UnsupportedLayoutError("HY4 SM120 serving requires block-FP8 weights")
        kv_dtype = getattr(args, "kv_dtype", "bfloat16")
        if kv_dtype not in ("bf16", "bfloat16"):
            raise NotImplementedError(
                f"HyV4Initializer.planner: kv_dtype={kv_dtype!r} is not implemented"
            )

        basic.device = "cpu"
        basic.device_torch = torch.device("cpu")
        basic.weight_dtype = basic.kv_dtype = basic.activation_dtype = basic.attention_dtype = "bfloat16"
        basic.weight_dtype_torch = basic.kv_dtype_torch = basic.activation_dtype_torch = torch.bfloat16
        if rich.quantization == "fp8":
            basic.weight_dtype = "float8_e4m3fn"
            basic.weight_dtype_torch = torch.float8_e4m3fn
        basic.world_size = getattr(args, "world_size", 1)
        basic.rank = getattr(args, "rank", getattr(args, "global_rank", 0))

        prefill_attn_tp = _resolve_hy4_attention_tp(
            getattr(args, "prefill_attention_tp", None),
            basic.world_size,
            rich.num_attention_heads,
            "--prefill-attention-tp",
        )
        decode_tp = getattr(args, "decode_attention_tp", None)
        if decode_tp is None and sm120:
            decode_tp = min(8, basic.world_size)
        decode_attn_tp = _resolve_hy4_attention_tp(
            decode_tp,
            basic.world_size,
            rich.num_attention_heads,
            "--decode-attention-tp",
        )
        local_world = getattr(args, "local_world_size", None)
        if local_world is None:
            nodes = getattr(args, "nnodes", 1)
            if type(nodes) is not int or nodes < 1 or basic.world_size % nodes:
                raise UnsupportedLayoutError(f"Invalid HY4 node count {nodes}")
            local_world = basic.world_size // nodes
        if (type(local_world) is not int or local_world < 1 or basic.world_size % local_world
                or local_world % prefill_attn_tp or local_world % decode_attn_tp):
            raise UnsupportedLayoutError(
                f"HY4 local_world_size={local_world} must divide world_size={basic.world_size} "
                f"and contain whole prefill TP{prefill_attn_tp} and decode TP{decode_attn_tp} groups"
            )
        basic.local_world_size = local_world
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
        fast_prefill = (prefill_attn_tp > 1) or (mode == "resident_ep") or rich.quantization == "fp8"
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
                    rich, prefill_attn_tp, prefill_moe_ep=(
                        1 if rich.quantization == "fp8" and mode == "streamed" else basic.world_size
                    ),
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
        if rich.quantization == "fp8" and resident != shard_size:
            raise UnsupportedLayoutError("HY4 FP8 decode requires resident EP")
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
        if sm120:
            capacity = device_facts.total_memory_bytes if device_facts is not None else 72 * _GIB
            if self.decode_resident_weight_bytes > capacity:
                raise UnsupportedLayoutError(
                    f"HY4 SM120 resident EP{basic.world_size} TP{decode_attn_tp} requires "
                    f"{self.decode_resident_weight_bytes} bytes "
                    f"({self.decode_projection_and_embedding_bytes / _GIB:.2f} GiB plus FP32 iHC), "
                    f"exceeding {capacity} bytes ({capacity / _GIB:.2f} GiB). "
                    "HY4 FP8 decode requires resident EP regardless of prefill mode."
                )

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
        if rich.quantization == "fp8":
            module_keys["attn_fp8"] = f"attn_fp8_{first_moe}"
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

        if rich.quantization == "fp8":
            buffers.tensor_dtypes = {
                module: {name: tensor.dtype for name, tensor in parameter_server.get_weights(key).items()}
                for module, key in module_keys.items()
            }
            local = layout_bytes(expert_layout(experts_per_rank, rich.hidden_size,
                                              rich.moe_intermediate_size))
            self.decode_routed_weight_bytes = local * (rich.num_hidden_layers - first_moe)
            self.prefill_routed_weight_bytes = (
                self.decode_routed_weight_bytes if basic.prefill_moe_mode == "resident_ep"
                else layout_bytes(expert_layout(rich.n_routed_experts, rich.hidden_size,
                                                rich.moe_intermediate_size))
            )

            # Resident accounting includes every block-FP8 matrix and its
            # FP32 scales. Streamed ranks own one packed layer plus two
            # routed transfer slots. Streamed attention owns two gate/O slots.
            prefill = basic.server_layout.prefill
            decode_tp = basic.server_layout.decode.attention.group_size
            prefill_tp = prefill.attention.group_size
            width = rich.num_attention_heads * rich.v_head_dim
            layers = rich.num_hidden_layers - first_moe
            hidden = rich.hidden_size
            self.decode_fp8_weight_bytes = (
                self.decode_routed_weight_bytes + layers * 2 * block_weight_bytes(width // decode_tp, hidden)
            )
            other, ihc = _non_fp8_decode_bytes(rich, decode_tp)
            self.decode_projection_and_embedding_bytes = self.decode_fp8_weight_bytes + other
            self.decode_resident_weight_bytes = self.decode_projection_and_embedding_bytes + ihc
            attn_slots = layers if prefill.attention.residency == RESIDENCY_RESIDENT else 2
            self.prefill_fp8_weight_bytes = (
                self.prefill_routed_weight_bytes + attn_slots * 2 * block_weight_bytes(width // prefill_tp, hidden)
            )
            if basic.prefill_moe_mode == "streamed":
                self.prefill_fp8_weight_bytes += 2 * layout_bytes(expert_layout(1, hidden, rich.moe_intermediate_size))

            self._project_graph_scratch(rich, basic, decode_tp, width, hidden)

        # MLA stores one compressed key record per token per layer.
        # Page counts, storage and auxiliary KV allocation belong to device setup.
        for kv in (self.config.Host_Paged_KV_Config, self.config.Device_Paged_KV_Config):
            kv.num_layers = rich.num_hidden_layers
            kv.num_k_heads = 1
            kv.k_head_dim = rich.compressed_kv_dim
            kv.kv_dtype = self.config.Basic_Config.kv_dtype

    def _project_graph_scratch(self, rich, basic, decode_tp, width, hidden):
        if basic.gpu_arch == "sm120":
            # Triton bypasses both the DeepGEMM workspace and its quantizer.
            self.decode_graph_fp8_scratch_bytes = 0
            self.decode_graph_fp8_quant_bytes = 0
            return

        from .decode_cuda_graph import (
            DEFAULT_HY4_TP1_BUCKETS,
            DEFAULT_HY4_TP8_BUCKETS,
        )

        buckets = DEFAULT_HY4_TP1_BUCKETS if decode_tp == 1 else DEFAULT_HY4_TP8_BUCKETS
        scratch = graph_scratch_layout(rich, max(buckets), basic.world_size, decode_tp)
        self.decode_graph_fp8_scratch_bytes = layout_bytes(scratch)
        if "layout" in scratch:
            rows, = scratch["layout"][0]
            moe_quant_bytes = quant_bytes(rows, hidden) + quant_bytes(rows, rich.moe_intermediate_size)
        else:
            # Masked decode scratch pre-allocates x_fp8/x_scale_mn/act_fp8/act_scale_mn.
            moe_quant_bytes = 0
        self.decode_graph_fp8_quant_bytes = max(
            moe_quant_bytes,
            quant_bytes(max(buckets), hidden), quant_bytes(max(buckets), width // decode_tp),
        )


class HyV4Initializer:
    """Load the checkpoint and plan the host-side engine inputs."""

    def __init__(self, input_arguments):
        refuse_debug_num_layers(getattr(input_arguments, "debug_num_layers", None))
        self.load_dfly = getattr(input_arguments, "load_dfly", False)
        refuse_deferred_requests(getattr(input_arguments, "requested_weight_keys", None),
                                 load_dfly=self.load_dfly)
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
            load_dfly=self.load_dfly,
        )
        fp8_id = self.model_name.casefold() == "tencent/hy4-fp8"
        if fp8_id != (self.loaded_model_config.quantization == "fp8"):
            raise ValueError(
                f"HY4 identifier {self.model_name!r} conflicts with checkpoint "
                f"precision {self.loaded_model_config.quantization!r}"
            )
        self.loaded_model_config._name_or_path = self.model_name
        self.model_config = self._parse_model_config()
        self.device = getattr(input_arguments, "device", getattr(input_arguments, "local_rank", 0))
        self._input_arguments = input_arguments
        if not self._uses_publication:
            server = HyV4ParameterServer(self.checkpoint_path, self.loaded_model_config,
                                        load_dfly=self.load_dfly)
            self.skeleton = server.skeleton
            self.skeleton_state_dict = server.skeleton_state_dict
            self._plan_host(server)

    def _plan_host(self, weights, *, device_facts=None):
        self.planner = _HyV4HostPlanner(
            self._input_arguments, self.loaded_model_config, weights, device_facts=device_facts,
        )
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
        model_config.vision_config = rich.vision_config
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
            torch.cuda.set_device(self.device)
            facts = None
            capability = None
            if self.loaded_model_config.quantization == "fp8":
                capability = torch.cuda.get_device_capability()
                if capability[0] == 12:
                    facts = detect_device_facts(self.device)
                elif capability != (9, 0):
                    raise NotImplementedError("HY4 block-FP8 serving requires SM90 or SM120")
            self._plan_host(
                PublishedWeights(weights_storage, self.skeleton_state_dict, load_dfly=self.load_dfly),
                device_facts=facts,
            )

            config = self.engine_config
            basic = config.Basic_Config
            if basic.gpu_arch == "sm120" and capability != (12, 0):
                raise UnsupportedLayoutError(f"HY4 FP8 layout requires SM120, got {capability}")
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
            if self.loaded_model_config.quantization == "fp8":
                buffers.num_prefill_module_buffer["attn_fp8"] = buffers.num_prefill_module_buffer["attn"]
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
