"""HY4-A49B host construction for the planner's phase layouts (C1, K5)."""

from batchgen.parallel_declaration import (
    GRAPH_MODE_OFF,
    LAYOUT_PHASES,
    RESIDENCY_PARTIAL,
    RESIDENCY_RESIDENT,
    DecodeGraphDeclaration,
    ParallelDeclarationError,
    UnsupportedLayoutError,
    check_planned_server_layout,
    planned_resident_experts,
    read_supported_layouts,
    replicated_prefill_world_ep_decode,
)

from .config import HyV4Config


def resolve_decode_expert_split(config, ep_config, world_size):
    """Resolve the shard size and resident count for a single-node host plan."""
    if type(world_size) is not int or not 1 <= world_size <= 8:
        raise UnsupportedLayoutError(
            f"HY4-A49B single-node layout requires world_size in [1, 8], got {world_size!r}"
        )
    shard_size, remainder = divmod(config.n_routed_experts, world_size)
    if shard_size < 1 or remainder:
        raise UnsupportedLayoutError(
            f"HY4-A49B decode world-EP layout over {world_size} ranks cannot evenly "
            f"partition {config.n_routed_experts} routed experts"
        )
    ratio = ep_config.offloading_ratio
    if not 0 <= ratio <= 1 or (ratio and not ep_config.enable_offloading):
        raise UnsupportedLayoutError(
            f"HY4-A49B decode world-EP layout refuses offloading_ratio={ratio!r} "
            f"with enable_offloading={ep_config.enable_offloading!r}"
        )
    resident = shard_size
    if ep_config.enable_offloading:
        _, resident = planned_resident_experts(ep_config, world_size, config.n_routed_experts)
    if not 0 < resident <= shard_size:
        raise UnsupportedLayoutError(
            f"HY4-A49B decode ep{world_size} layout refuses {resident} resident "
            f"routed experts out of {shard_size} per rank; it requires a resident "
            "or partial shard"
        )
    return shard_size, resident


class HyV4ParallelStrategyManager:

    # Prefill streams both DP modules (C2/K4). Decode uses DP attention and
    # world-EP MoE, with the residency selected by the plan.
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode()
    decode_prewarm_compiles_kernels = False
    NUM_TOTAL_EXPERTS = HyV4Config.n_routed_experts
    NUM_LAYERS = HyV4Config.num_hidden_layers
    FIRST_K_DENSE = HyV4Config.first_k_dense_replace
    HIDDEN_SIZE = HyV4Config.hidden_size

    def __init__(
        self,
        loaded_model_config,
        engine_config,
        model_config,
        core_engine,
        skeleton_state_dict,
        local_rank,
        global_rank,
        world_size,
    ):
        basic = engine_config.Basic_Config
        layout = basic.server_layout
        check_planned_server_layout(type(self), layout, world_size)
        if (basic.world_size, basic.rank) != (world_size, global_rank):
            raise ParallelDeclarationError(
                "HyV4ParallelStrategyManager.__init__: planned world/rank "
                f"{basic.world_size}/{basic.rank} differs from worker {world_size}/{global_rank}"
            )
        if local_rank != global_rank or not 0 <= global_rank < world_size:
            raise ParallelDeclarationError(
                "HyV4ParallelStrategyManager.__init__: invalid single-node layout "
                f"ranks local={local_rank}, global={global_rank}, world={world_size}"
            )
        if basic.enable_cuda_graphs:
            raise NotImplementedError(
                "HyV4ParallelStrategyManager.__init__: enable_cuda_graphs is unavailable "
                "in host construction"
            )
        ep = engine_config.EP_Config
        shard_size, resident = resolve_decode_expert_split(loaded_model_config, ep, world_size)
        residency = RESIDENCY_RESIDENT if resident == shard_size else RESIDENCY_PARTIAL
        if ep.num_local_expert_per_layer != resident or layout.decode.moe.residency != residency:
            raise ParallelDeclarationError(
                "HyV4ParallelStrategyManager.__init__: decode layout "
                f"{layout.decode.render()} conflicts with the EP split "
                f"({resident}/{shard_size} resident experts per rank, {residency})"
            )

        self.server_layout = layout
        self.loaded_model_config = loaded_model_config
        self.engine_config = engine_config
        self.model_config = model_config
        self.core_engine = core_engine
        self.skeleton_state_dict = skeleton_state_dict
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size
        self.rank = global_rank
        self.weight_copy_task = {}
        self.model = None
        self.prefill_instance = None
        self.decode_instance = None
        self.persistent_phase_instances = False

    def parallel_declaration(self, decode_graph_state=None):
        if decode_graph_state is None:
            decode_graph_state = DecodeGraphDeclaration.off()
        if (
            not isinstance(decode_graph_state, DecodeGraphDeclaration)
            or decode_graph_state.mode != GRAPH_MODE_OFF
        ):
            raise NotImplementedError(
                "HyV4ParallelStrategyManager.parallel_declaration: decode CUDA graph "
                f"{decode_graph_state!r} is unavailable in host construction"
            )
        return self.server_layout.declaration(decode_graph_state)

    def phase_enter(self, key, ctx):
        raise NotImplementedError(
            f"HyV4ParallelStrategyManager.phase_enter: {key.phase} device build "
            "and forward are unavailable in host construction"
        )

    def admit(self, key, ctx):
        raise NotImplementedError(
            f"HyV4ParallelStrategyManager.admit: {key.phase} device admission "
            "is unavailable in host construction"
        )

    def phase_exit(self, key, mode):
        raise NotImplementedError(
            f"HyV4ParallelStrategyManager.phase_exit: {key.phase} {mode.value} "
            "is unavailable in host construction"
        )

    def holds_instance(self, phase: str) -> bool:
        if phase not in LAYOUT_PHASES:
            raise ValueError(f"HyV4ParallelStrategyManager.holds_instance: unsupported phase {phase!r}")
        return getattr(self, f"{phase}_instance") is not None

    def configure_prefill(self):
        raise NotImplementedError(
            "HyV4ParallelStrategyManager.configure_prefill: device build, "
            "packed/paged attention and grouped MoE are unavailable in host construction"
        )

    def configure_decoding(self, padding_bsz, comm):
        raise NotImplementedError(
            "HyV4ParallelStrategyManager.configure_decoding: device build, "
            "paged attention and grouped MoE are unavailable in host construction"
        )

    def share_skeleton_on_device(self):
        raise NotImplementedError(
            "HyV4ParallelStrategyManager.share_skeleton_on_device: device weights "
            "are unavailable in host construction"
        )

    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        raise NotImplementedError(
            "HyV4ParallelStrategyManager.prewarm_decode_graphs: device prewarm "
            "is unavailable in host construction"
        )


read_supported_layouts(HyV4ParallelStrategyManager)
