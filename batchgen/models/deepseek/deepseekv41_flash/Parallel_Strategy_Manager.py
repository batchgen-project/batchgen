"""Single-node V4.1 Flash worker layout, phase bindings and graph declaration."""

from batchgen.contracts.parallel_declaration import (
    DecodeGraphDeclaration,
    LayoutSupport,
    ModuleParallelism,
    ModuleSupport,
    PhaseLayout,
    ServerLayout,
    UnsupportedLayoutError,
    check_planned_server_layout,
    check_requested_group_sizes,
    replicated_prefill_world_ep_decode_layout,
)
from batchgen.contracts.phase_lifecycle import ExitMode
from batchgen.hardware.machine_family import MachineFamily

from .tensor_contract import BackboneConfig, build_v41_weight_contract
from .wrappers import bind_layer_weights

MODULE_CONTRACT = {
    "purpose": "Resolve V4.1 DP prefill and resident EP decode, then bind rank-local phase weights.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "DeepSeekV41FlashParallelStrategyManager._instances",
        "DeepSeekV41FlashParallelStrategyManager._active",
        "DeepSeekV41FlashParallelStrategyManager._graph",
        "DeepSeekV41FlashParallelStrategyManager._sealed",
        "DeepSeekV41FlashParallelStrategyManager._comm",
        "DeepSeekV41FlashParallelStrategyManager.attn_tp_group",
        "DeepSeekV41FlashParallelStrategyManager._group_rows",
        "DeepSeekV41FlashParallelStrategyManager._rows_per_rank",
        "DeepSeekV41FlashParallelStrategyManager.host_pages",
        "DeepSeekV41FlashParallelStrategyManager.model",
    ),
    "allowed_collaborators": (
        "batchgen.config.config",
        "batchgen.hardware.machine_family",
        "batchgen.contracts.parallel_declaration",
        "batchgen.contracts.phase_lifecycle",
        "batchgen.models.deepseek.deepseekv41_flash.deepseekv41_flash_parameter_server",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
        "batchgen.models.kv_profiles",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
    ),
}


def plan_layout(args, machine_family):
    """Check launch overrides before a worker publishes or allocates any tensors."""
    decode_tp = getattr(args, "decode_attention_tp", None)
    layout = DeepSeekV41FlashParallelStrategyManager.resolve_layout(
        machine_family, args.world_size, decode_attention_tp=1 if decode_tp is None else decode_tp
    )
    if getattr(args, "nnodes", 1) != 1 or getattr(
        args, "distributed_weight_config", None
    ):
        raise UnsupportedLayoutError(
            "deepseek_v41 requires a single node without distributed weights"
        )
    if getattr(args, "prefill_moe_mode", None) not in (None, "streamed"):
        raise UnsupportedLayoutError(
            f"deepseek_v41 prefill_moe_mode={args.prefill_moe_mode!r}"
        )
    if getattr(args, "enable_ep_with_offloading", False) or getattr(
        args, "ep_offloading_ratio", 0
    ):
        raise UnsupportedLayoutError(
            "deepseek_v41 decode EP8 must be resident, offloading is unsupported"
        )
    if getattr(args, "decode_eplb_mode", "off") != "off" or getattr(
        args, "decode_eplb_map", None
    ):
        raise UnsupportedLayoutError(
            "deepseek_v41 requires contiguous EP8, decode_eplb is unsupported"
        )
    check_requested_group_sizes(
        "deepseek_v41",
        layout,
        {
            (phase, module): getattr(args, f"{phase}_{flag}", None)
            for phase in ("prefill", "decode")
            for module, flag in (
                ("attention", "attention_tp"),
                ("moe", "moe_ep"),
            )
        },
    )
    return layout


_TP_DIMS = {
    "attn.attn_sink": 0,
    "attn.wo_a.weight": 0,
    **{
        f"{prefix}.{field}": dim
        for prefix, dim in (
            ("attn.wq_b", 0), ("attn.wo_b", 1),
            ("ffn.shared_experts.w1", 0), ("ffn.shared_experts.w3", 0),
            ("ffn.shared_experts.w2", 1),
        )
        for field in ("weight", "scale")
    },
}


def _rank_weights(config, layout, rank, weights):
    """Shard backbone projections by TP and routed experts by EP."""
    layers = [{"attn": {}, "ffn": {}} for _ in range(config.num_hidden_layers)]
    other = {}
    tp = layout.attention.group_size
    tp_rank = rank % tp
    ep = layout.moe.group_size
    for name, spec in build_v41_weight_contract(config).items():
        if spec.codec == "wo_a_scale":
            continue
        if spec.expert_id is not None:
            count = (
                config.dspark_n_routed_experts
                if name.startswith("mtp.")
                else config.n_routed_experts
            )
            if count % ep:
                raise UnsupportedLayoutError(
                    f"{count} experts cannot be split across EP{ep}"
                )
            if spec.expert_id // (count // ep) != rank % ep:
                continue
        if name.startswith("layers."):
            _, i, suffix = name.split(".", 2)
            module, _, leaf = suffix.partition(".")
            if module in ("attn", "ffn"):
                value = weights[name]
                if tp > 1 and suffix in _TP_DIMS:
                    dim = _TP_DIMS[suffix]
                    size = value.size(dim)
                    if size % tp:
                        raise UnsupportedLayoutError(f"{name} cannot be split across TP{tp}")
                    piece = size // tp
                    value = value.narrow(dim, tp_rank * piece, piece).contiguous()
                layers[int(i)][module][leaf] = value
                continue
        other[name] = weights[name]
    return layers, other


class DeepSeekV41FlashParallelStrategyManager:
    SUPPORTED_FAMILIES = (
        MachineFamily.H200,
        MachineFamily.B200,
        MachineFamily.B300,
        MachineFamily.PRO5000,
    )
    SUPPORTED_LAYOUTS = {
        "prefill": (
            LayoutSupport(
                ModuleSupport("dp", ("streamed",)),
                ModuleSupport("dp", ("streamed",)),
            ),
        ),
        "decode": (
            LayoutSupport(
                ModuleSupport("dp", ("resident",)),
                ModuleSupport("ep", ("resident",), 8),
            ),
            LayoutSupport(
                ModuleSupport("tp", ("resident",), 8),
                ModuleSupport("ep", ("resident",), 8),
            ),
        ),
    }
    decode_prewarm_compiles_kernels = True
    rank_token_counts_on_cpu = True

    @classmethod
    def _validate_machine(cls, machine_family, world_size):
        if machine_family not in cls.SUPPORTED_FAMILIES:
            raise UnsupportedLayoutError(
                f"deepseek_v41 unsupported machine family {machine_family!r}"
            )
        if type(world_size) is not int or world_size != 8:
            raise UnsupportedLayoutError(
                f"deepseek_v41 DP8/EP8 requires world_size=8, got {world_size!r}"
            )

    @classmethod
    def resolve_layout(cls, machine_family, world_size=8, *, decode_attention_tp=1):
        cls._validate_machine(machine_family, world_size)
        layout = replicated_prefill_world_ep_decode_layout(
            world_size, decode_moe_fully_resident=True
        )
        if type(decode_attention_tp) is not int or decode_attention_tp not in (1, 8):
            raise UnsupportedLayoutError(f"deepseek_v41 --decode-attention-tp={decode_attention_tp}")
        if decode_attention_tp == 8:
            layout = ServerLayout(
                prefill=layout.prefill,
                decode=PhaseLayout("decode", ModuleParallelism("tp", "resident", 8),
                                   layout.decode.moe, world_size),
            )
        check_planned_server_layout(cls, layout, world_size)
        return layout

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
        self.server_layout = basic.server_layout
        check_planned_server_layout(type(self), self.server_layout, world_size)
        self._validate_machine(basic.machine_family, world_size)
        if local_rank != global_rank or not 0 <= global_rank < world_size:
            raise UnsupportedLayoutError(
                f"deepseek_v41 single-node ranks {local_rank=}, {global_rank=}"
            )
        if not basic.enable_cuda_graphs:
            raise UnsupportedLayoutError(
                "deepseek_v41 requires CUDA graphs for resident EP8 decode"
            )
        self.attn_tp_size = self.server_layout.decode.attention.group_size
        self.attn_tp_group = None
        self._group_rows = None
        deployed = getattr(basic, "max_model_len", None)
        if type(deployed) is int and deployed > 0:
            if deployed > loaded_model_config.max_position_embeddings:
                raise ValueError(
                    f"deepseek_v41 exceeds max_position_embeddings="
                    f"{loaded_model_config.max_position_embeddings}"
                )
            if deployed != getattr(loaded_model_config, "serving_max_length", None):
                loaded_model_config.serving_max_length = deployed
                engine_config.KV_Storage_Config.reserved_length = deployed
                ws_fn = getattr(
                    loaded_model_config, "prefill_prefix_pool_workspace_bytes_fn", None
                )
                if callable(ws_fn):
                    from batchgen.config.config import (
                        prefill_token_cap_for_mode,
                    )

                    batching = engine_config.Module_Batching_Config
                    batching.prefill_prefix_pool_workspace_bytes = ws_fn(
                        loaded_model_config,
                        prefill_token_cap_for_mode(batching, basic.prefill_moe_mode),
                    )
        self.config = loaded_model_config
        self.device = basic.device_torch
        self.rank = global_rank
        self.world_size = world_size
        self.core_engine = core_engine
        self.host_pages = None
        self._rows_per_rank = None
        self._instances = {}
        self._active = None
        self._graph = DecodeGraphDeclaration.off()
        self.model = None
        self._comm = None
        self._sealed = False

    def set_comm(self, comm):
        if self.holds_instance("decode") and self._comm is not comm:
            raise RuntimeError(
                "cannot change the communicator of a held EP8 decode phase"
            )
        self._comm = comm

    def parallel_declaration(self, decode_graph_state=None):
        graph = self._graph
        if (
            decode_graph_state is not None
            and decode_graph_state != DecodeGraphDeclaration.off()
        ):
            if graph.mode != "off" and graph != decode_graph_state:
                raise UnsupportedLayoutError(
                    "deepseek_v41 conflicting decode graph declarations"
                )
            graph = decode_graph_state
        return self.server_layout.declaration(graph)

    def default_prefill_moe_mode(self):
        return self.server_layout.prefill.moe.residency

    def prefill_pool_layout(self):
        """Pool the packed window rows including their UE8M0 scales."""
        from batchgen.models.kv_profiles import DEEPSEEK_V41_FLASH_PROFILE

        profile = DEEPSEEK_V41_FLASH_PROFILE
        layers = self.config.num_hidden_layers
        return {
            "num_layers": layers,
            "num_kv_heads": profile.num_k_heads,
            "k_head_dim": profile.k_head_dim,
            "v_head_dim": profile.v_head_dim,
            "layer_map": tuple(range(layers)),
        }

    def set_prefill_moe_mode(self, mode):
        if mode != self.default_prefill_moe_mode():
            raise UnsupportedLayoutError(
                f"deepseek_v41 prefill_moe_mode={mode!r}"
            )

    def _held_decode(self):
        instance = self._instances.get("decode")
        return instance[2] if instance is not None else None

    def _build(self, layout, ctx):
        # The eager CPU reference cannot execute grouped MoE or paged CSA2.
        factory = getattr(self.config, "serving_model_factory", None)
        if not callable(factory):
            raise RuntimeError(
                "deepseek_v41 requires a serving_model_factory for paged CSA2 and grouped MoE"
            )
        from .deepseekv41_flash_parameter_server import published_weights

        layers, other = _rank_weights(
            BackboneConfig.from_config(self.config),
            layout,
            self.rank,
            published_weights(self.config.parameter_server),
        )
        other_phase = "prefill" if layout.phase == "decode" else "decode"
        if other_phase in self._instances:
            peer = self._instances[other_phase][2]
            if hasattr(peer, "shared_phase_weights"):
                shared = peer.shared_phase_weights()
                if not shared.keys() <= other.keys():
                    raise ValueError("unexpected V4.1 shared phase weight")
                other.update(shared)
        model = factory(
            config=self.config,
            layout=layout,
            rank=self.rank,
            device=self.device,
            comm=ctx.comm,
            max_num_seq=ctx.max_num_seq,
            weights=other,
        )
        try:
            if layout.phase == "prefill" and hasattr(model, "attach_decode_provider"):
                model.attach_decode_provider(self._held_decode, other)
            if (layout.phase == "decode" and "prefill" in self._instances
                    and hasattr(model, "adopt_staged_draft")):
                model.adopt_staged_draft(peer)
            bind_layer_weights(model, layers, layout, self.device)
            if hasattr(model, "attach_host"):
                if self.host_pages is None:
                    from batchgen.models.kv_profiles import (
                        DEEPSEEK_V41_FLASH_PROFILE,
                    )

                    from .serving_kv import HostPages

                    self.host_pages = HostPages(
                        model.config, self.core_engine.host_paged_kv_worker_view,
                        DEEPSEEK_V41_FLASH_PROFILE.page_size, self.device,
                        self.rank, self.world_size,
                    )
                model.attach_host(self.host_pages)
            return model.eval()
        except BaseException:
            if hasattr(model, "close"):
                model.close()
            self.release_class_level_buffers()
            raise

    def phase_enter(self, key, ctx):
        layout = self.server_layout.phase(key.phase)
        if key.prefill_moe_mode is not None:
            self.set_prefill_moe_mode(key.prefill_moe_mode)
        if self._active is not None and self._active != key:
            raise RuntimeError("exit the active V4.1 phase before switching")
        if key.phase == "decode":
            if (
                ctx.comm is None
                or type(ctx.max_num_seq) is not int
                or ctx.max_num_seq < 1
            ):
                raise ValueError(
                    "deepseek_v41 decode requires comm and positive max_num_seq"
                )
            self.set_comm(ctx.comm)
            if self.attn_tp_size > 1 and self.attn_tp_group is None:
                import torch.distributed as dist

                if dist.is_initialized() and dist.get_world_size() == self.attn_tp_size:
                    self.attn_tp_group = dist.group.WORLD
            if self._sealed and not self.holds_instance("decode"):
                raise RuntimeError(
                    "cannot rebuild captured EP8 decode after readiness"
                )
        if key.phase not in self._instances:
            self._instances[key.phase] = (
                key,
                ctx.max_num_seq,
                self._build(layout, ctx),
            )
        held, width, model = self._instances[key.phase]
        if held != key or (key.phase == "decode" and ctx.max_num_seq > width):
            raise UnsupportedLayoutError(
                f"deepseek_v41 incompatible held phase {held!r}, width={width}"
            )
        if self._active is None and hasattr(model, "resume"):
            model.resume()
        rows = self._group_rows if self.attn_tp_size > 1 else self._rows_per_rank
        if (
            key.phase == "decode" and rows is not None
            and hasattr(model, "set_num_tokens_per_rank")
        ):
            model.set_num_tokens_per_rank(rows)
        self._active = key
        self.model = model
        # Wrappers own the copy stream, so no native weight-pass tasks are queued.
        return model, {}

    def holds_instance(self, phase: str) -> bool:
        self.server_layout.phase(phase)
        return phase in self._instances

    def phase_exit(self, key, mode):
        if (
            not self.holds_instance(key.phase)
            or self._instances[key.phase][0] != key
        ):
            raise ValueError(f"deepseek_v41 unknown phase key {key!r}")
        if mode not in (ExitMode.RETIRE, ExitMode.SUSPEND) or (
            mode is ExitMode.SUSPEND and key != self._active
        ):
            raise ValueError(f"deepseek_v41 invalid exit {mode!r} for {key!r}")
        model = self._instances[key.phase][2]
        if mode is ExitMode.RETIRE and hasattr(model, "close"):
            model.close()
        elif mode is ExitMode.SUSPEND and hasattr(model, "suspend"):
            model.suspend()
        if key.phase == "decode":
            self._group_rows = None
        if key == self._active:
            self._active = self.model = None
            if key.phase == "decode":
                self._rows_per_rank = None
        if mode is ExitMode.RETIRE:
            del self._instances[key.phase]
            if key.phase == "decode":
                self._graph = DecodeGraphDeclaration.off()

    def admit(self, key, ctx):
        if key != self._active:
            raise ValueError("deepseek_v41 admission requires the active phase")
        self.model.admit(ctx)

    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        if self._active is None or self._active.phase != "decode":
            raise RuntimeError("deepseek_v41 capture requires active decode")
        if self._graph.mode == "graph" and decode_buckets is not None:
            if self._graph.buckets != tuple(decode_buckets):
                raise UnsupportedLayoutError(
                    "deepseek_v41 cannot replace the captured graph buckets"
                )
        if self._graph.mode == "graph" and hasattr(self.model, "primary"):
            primary = getattr(gpu_manager, "primary", gpu_manager)
            if self.model.primary is not primary:
                raise RuntimeError("cannot replace the captured V4.1 GPU page pool")
        if self._graph.mode == "off":
            buckets = self.model.prewarm_decode_graphs(
                gpu_manager, decode_buckets
            )
            declaration = DecodeGraphDeclaration("graph", tuple(buckets))
            if declaration.buckets[-1] < self._instances["decode"][1]:
                raise UnsupportedLayoutError(
                    "deepseek_v41 graph buckets do not cover max_num_seq"
                )
            self._graph = declaration

    def arm_late_compile_guard(self):
        if self._graph.mode != "graph":
            raise RuntimeError(
                "deepseek_v41 decode graphs must be captured before readiness"
            )
        decode = self._instances["decode"][2]
        if hasattr(decode, "seal"):
            decode.seal()
        self._sealed = True

    @property
    def decode_graphs_persist_across_suspend(self):
        return self._graph.mode == "graph"

    @property
    def decode_experts_resident(self):
        if not self.holds_instance("decode"):
            return False
        store = getattr(self._instances["decode"][2], "expert_store", None)
        return store.arena.is_mapped if store is not None else self._active is not None and (
            self._active.phase == "decode"
        )

    def set_num_tokens_per_rank(self, num_tokens_per_rank):
        """Use the worker's scheduling-boundary maximum on every EP peer."""
        if type(num_tokens_per_rank) is not int or num_tokens_per_rank < 0:
            raise ValueError("invalid V4.1 peer token count")
        self._rows_per_rank = num_tokens_per_rank
        if self.attn_tp_size > 1:
            return
        if self._active is not None and self._active.phase == "decode":
            self.model.set_num_tokens_per_rank(num_tokens_per_rank)

    def set_rank_token_counts(self, all_rank_counts):
        if self.attn_tp_size == 1:
            return
        if hasattr(all_rank_counts, "numel"):
            rows = int(all_rank_counts.max().item()) if all_rank_counts.numel() else 0
        else:
            rows = int(max(all_rank_counts, default=0))
        self._group_rows = rows
        if self._active is not None and self._active.phase == "decode":
            self.model.set_num_tokens_per_rank(rows)

    def prepare_model_attention_for_phase(self, model, phase):
        if (
            model is not self.model
            or self._active is None
            or self._active.phase != phase
        ):
            raise RuntimeError(
                f"deepseek_v41 mismatched attention phase {phase!r}"
            )

    def on_decode_step_metadata(self, cache_seqlens, index_topk):
        self.model.on_decode_step_metadata(cache_seqlens, index_topk)

    def on_decode_step_empty(self):
        self.model.on_decode_step_empty()

    def on_decode_round_cleanup(self):
        self._group_rows = None
        self._rows_per_rank = None
        if self._active is not None and self._active.phase == "decode":
            self.model.on_decode_round_cleanup()

    # Required worker diagnostics. No class-level buffers or optional trace producers.
    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank):
        return None

    def flush_decode_dispatch_trace(self, reason, rank):
        return None

    def release_class_level_buffers(self):
        if not self._instances and self.host_pages is not None:
            self.host_pages.close()
            self.host_pages = None

    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled):
        return None

    def emit_prefill_profile_log(
        self, profile_topk, rank, local_rank, core_engine, weight_passes
    ):
        return None

    def log_prefill_timing(self):
        return None

    def log_decode_timing(self):
        return None
