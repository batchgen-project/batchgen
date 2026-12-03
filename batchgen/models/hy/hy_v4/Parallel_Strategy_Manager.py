"""HY4-A49B phase assembly for the planner's layouts (C1, K5)."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
from torch import nn
from torch.distributed import ProcessGroup

from batchgen.distributed.utils import StatelessProcessGroup
from batchgen.parallel_declaration import (
    GRAPH_MODE_OFF,
    LAYOUT_PHASES,
    PHASE_DECODE,
    PHASE_PREFILL,
    RESIDENCY_PARTIAL,
    RESIDENCY_RESIDENT,
    DecodeGraphDeclaration,
    ParallelDeclarationError,
    PhaseLayout,
    UnsupportedLayoutError,
    check_planned_server_layout,
    planned_resident_experts,
    read_supported_layouts,
    replicated_prefill_world_ep_decode,
)
from batchgen.phase_lifecycle import ExitMode, PhaseKey

from .config import HyV4Config
from .hy_v4_native import PublishedWeights
from .hy_v4_parameter_server import HyV4ParameterServer, _build_skeleton
from .model import HyV4ForCausalLM, HyV4RotaryEmbedding
from .wrappers import HyV4AttnWrapper, HyV4ExpertWrapper


@dataclass(frozen=True)
class _PhaseConfig:
    layout: PhaseLayout
    indexer_types: tuple[str, ...]
    first_k_dense_replace: int
    resident_experts: range
    streamed_experts: range
    padding_bsz: int | None = None
    comm: object | None = None

    @property
    def weight_mode(self):
        return self.layout.moe.residency


class _PhaseWeights:
    """Own phase host leases and route wrapper reads to resident or streamed weights."""

    def __init__(self, parameter_server, core_engine):
        self.parameter_server = parameter_server
        self.core_engine = core_engine
        self.host = {}
        self.resident_experts = {}
        self._releases = ExitStack()

    def acquire(self, key):
        self.host[key] = self.parameter_server.get_weights(key)
        self._releases.callback(self.parameter_server.free_weights_buffer_async, key)
        return self.host[key]

    def _device_queue(self, key):
        if self.core_engine is None:
            raise NotImplementedError(
                f"HyV4 streamed device weight lease: {key} requires a device copy queue"
            )
        return self.core_engine

    def get_weights(self, key):
        if key in self.resident_experts:
            return self.resident_experts[key]
        # The worker installs the phase task and opens the native weight pass.
        return self._device_queue(key).get_weights(key)

    def free_weights_buffer_async(self, key):
        # Resident reads borrow the phase lease. For streamed reads, the core
        # records its release event on the wrapper's current consumer stream.
        if key not in self.resident_experts:
            self._device_queue(key).free_weights_buffer_async(key)

    def close(self):
        try:
            self._releases.close()
        finally:
            self.resident_experts.clear()
            self.host.clear()


class _PhaseMoE(nn.Module):
    """Install the router and per-key wrappers for the phase's planned shard."""

    def __init__(self, gate, shared_expert, experts, *, phase, expert_range, comm):
        super().__init__()
        num_experts = gate.weight.size(0)
        if phase not in LAYOUT_PHASES:
            raise ValueError(f"HyV4 MoE unsupported phase={phase!r}")
        if phase == PHASE_PREFILL and expert_range != range(num_experts):
            raise ValueError("HyV4 prefill MoE expert_range must cover all routed experts")
        if (
            not 0 <= expert_range.start < expert_range.stop <= num_experts
            or expert_range.step != 1
            or num_experts % len(expert_range)
            or expert_range.start % len(expert_range)
            or tuple(experts) != tuple(map(str, expert_range))
        ):
            raise ValueError(f"HyV4 MoE unsupported expert_range={expert_range!r} or expert order")
        self.gate = gate
        self.shared_expert = shared_expert
        self.experts = nn.ModuleDict(experts)
        self.phase = phase
        self.expert_range = expert_range
        self.comm = comm

    def forward(self, hidden_states):
        assert isinstance(hidden_states, torch.Tensor) and hidden_states.ndim == 2, (
            "HyV4 MoE hidden_states must be shaped [tokens, hidden]"
        )
        if hidden_states.device.type == "cuda":
            return self._forward_serving(hidden_states)
        if hidden_states.device.type != "cpu":
            raise NotImplementedError(
                f"HyV4 MoE unsupported device.type={hidden_states.device.type!r}"
            )
        if len(self.experts) != self.gate.weight.size(0):
            raise NotImplementedError("HyV4 eager reference MoE requires the full routed expert set")
        return self._forward_replicated(hidden_states)

    def _forward_replicated(self, hidden_states):
        topk_weights, topk_indices = self.gate(hidden_states)
        routed = torch.zeros_like(hidden_states, dtype=torch.float32)
        # The CPU reference walks the schedule once, even for idle experts.
        for expert_id, expert in self.experts.items():
            rows, slots = (topk_indices == int(expert_id)).nonzero(as_tuple=True)
            weights = topk_weights[rows, slots].unsqueeze(-1)
            routed.index_add_(0, rows, expert(hidden_states[rows]).float() * weights)
        return routed.to(hidden_states.dtype) + self.shared_expert(hidden_states)

    def _forward_serving(self, hidden_states):
        num_experts, hidden_size = self.gate.weight.shape
        if hidden_states.size(1) != hidden_size:
            raise ValueError(f"HyV4 MoE hidden_states must have hidden size {hidden_size}")
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(f"HyV4 MoE unsupported hidden_states.dtype={hidden_states.dtype}")
        if self.phase == PHASE_PREFILL or len(self.expert_range) == num_experts:
            return self._forward_replicated(hidden_states)
        return self._forward_decode(hidden_states)

    def _decode_group(self, world_size):
        rank = self.expert_range.start // len(self.expert_range)
        group = getattr(self.comm, "group", None)
        if isinstance(group, StatelessProcessGroup):
            # The worker's stateless group holds rendezvous metadata. Its
            # world-EP ranks must agree with the worker's torch NCCL group.
            if (group.rank, group.world_size) != (rank, world_size):
                raise ValueError("HyV4 decode MoE comm.group differs from the planned expert shard")
            group = torch.distributed.group.WORLD
            if group is None or torch.distributed.get_backend(group) != "nccl":
                raise ValueError("HyV4 decode MoE stateless comm.group requires an NCCL world group")
        if not isinstance(group, ProcessGroup):
            raise ValueError("HyV4 decode MoE requires comm.group to provide a torch process group")
        if (group.rank(), group.size()) != (rank, world_size):
            raise ValueError("HyV4 decode MoE comm.group differs from the planned expert shard")
        return group

    def _forward_decode(self, hidden_states):
        num_experts = self.gate.weight.size(0)
        shard_size = len(self.expert_range)
        world_size = num_experts // shard_size
        group = self._decode_group(world_size)
        all_to_all = torch.distributed.all_to_all_single

        topk_weights, topk_indices = self.gate(hidden_states)
        flat_experts = topk_indices.flatten()
        send_order = flat_experts.argsort(stable=True)
        send_counts = flat_experts.new_zeros(num_experts)
        send_counts.scatter_add_(0, flat_experts, torch.ones_like(flat_experts))
        send_counts = send_counts.view(world_size, shard_size)
        recv_counts = torch.empty_like(send_counts)
        all_to_all(recv_counts, send_counts, group=group)

        # Variable all-to-all splits and expert batch sizes use host integers.
        send_counts_host, recv_counts_host = torch.stack((send_counts, recv_counts)).cpu().tolist()
        send_splits = [sum(counts) for counts in send_counts_host]
        recv_splits = [sum(counts) for counts in recv_counts_host]
        send_rows = send_order // topk_indices.size(1)
        dispatched = hidden_states.index_select(0, send_rows)
        received = hidden_states.new_empty((sum(recv_splits), hidden_states.size(1)))
        all_to_all(received, dispatched, recv_splits, send_splits, group=group)

        # Each source sends expert-ordered rows. Stable sorting preserves
        # source-rank order within each local expert.
        recv_experts = torch.arange(shard_size, device=hidden_states.device).repeat(world_size)
        recv_experts = recv_experts.repeat_interleave(
            recv_counts.flatten(), output_size=received.size(0),
        )
        recv_order = recv_experts.argsort(stable=True)
        expert_sizes = [sum(counts) for counts in zip(*recv_counts_host)]
        expert_inputs = received.index_select(0, recv_order).split(expert_sizes)
        grouped_outputs = torch.cat([
            expert(rows) for expert, rows in zip(self.experts.values(), expert_inputs, strict=True)
        ])
        expert_outputs = torch.empty_like(received).index_copy_(0, recv_order, grouped_outputs)
        returned = torch.empty_like(dispatched)
        all_to_all(returned, expert_outputs, send_splits, recv_splits, group=group)

        # Match the reference's FP32 addition order for each original token.
        slot_outputs = torch.empty_like(returned).index_copy_(0, send_order, returned)
        weighted = slot_outputs.view(*topk_indices.shape, hidden_states.size(1)).float()
        weighted = weighted * topk_weights.unsqueeze(-1)
        expert_order = topk_indices.argsort(dim=1).unsqueeze(-1).expand_as(weighted)
        routed = torch.zeros_like(hidden_states, dtype=torch.float32)
        for contribution in weighted.gather(1, expert_order).unbind(dim=1):
            routed.add_(contribution)
        return routed.to(hidden_states.dtype) + self.shared_expert(hidden_states)


class _PhaseModel(HyV4ForCausalLM):
    """Expose padded prefill and one-token-per-sequence paged decode."""

    def forward(self, input_ids, attention_mask=None, position_ids=None, *, use_cache=False):
        attn = self.model.layers[0].self_attn
        attn.require_eager_layout()
        if use_cache:
            raise NotImplementedError("HyV4 eager forward does not support use_cache=True")
        if attn.uses_paged_decode:
            if input_ids.ndim != 2 or input_ids.size(1) != 1:
                raise NotImplementedError("HyV4 paged decode requires input_ids shaped [batch, 1]")
            logits = super().forward(input_ids, attention_mask=attention_mask, position_ids=position_ids)
            return SimpleNamespace(logits=logits.unsqueeze(1))
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.size(1) == 0:
            raise ValueError("HyV4 eager forward requires input_ids shaped [1, tokens]")
        if attention_mask is not None and not attention_mask.is_floating_point():
            if attention_mask.shape != input_ids.shape:
                raise ValueError("HyV4 eager padding attention_mask must match input_ids")
            tokens = input_ids.size(1)
            mask = self.model.embed_tokens.weight.new_full((tokens, tokens), float("-inf"))
            mask.triu_(1)
            attention_mask = mask.masked_fill(~attention_mask.bool(), float("-inf"))
        logits = super().forward(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        if attn.phase == PHASE_PREFILL and attn.host_paged_kv_worker_view is not None:
            # The worker samples the last row. Drop logits for right padding.
            logits = logits[:attn.serving_prefill_length(input_ids.size(1))]
        return SimpleNamespace(logits=logits.unsqueeze(0))


@dataclass
class _PhaseInstance:
    key: PhaseKey
    config: _PhaseConfig
    model: HyV4ForCausalLM
    weight_copy_task: dict[str, list[str]]
    weights: _PhaseWeights


def _weight_dtype(name):
    if (
        name == "learnable_sink_param"
        or name.endswith("e_score_correction_bias")
        or any(
            component in ("hc_attn_layer", "hc_mlp_layer", "hc_head")
            for component in name.split(".")
        )
    ):
        # Released-FP32 tensors keep FP32 (K7): sinks, iHC carriers, and the
        # router's selection-bias vector.
        return torch.float32
    return torch.bfloat16


def _copy_weights(weights, device):
    return {
        name: tensor.to(
            device=device,
            dtype=tensor.dtype if ".indexer.k_norm." in name else _weight_dtype(name),
        )
        for name, tensor in weights.items()
    }


def _bind_parameter(model, name, tensor):
    parent, leaf = name.rsplit(".", 1)
    model.get_submodule(parent).register_parameter(leaf, nn.Parameter(tensor, requires_grad=False))


def resolve_decode_expert_split(config, ep_config, world_size):
    """Resolve the shard size and resident count for the host plan.

    One node runs 1..8 ranks; a multi-node world is whole nodes of 8 ranks
    (the H20/H200 node form this layout is declared for).
    """
    if type(world_size) is not int or world_size < 1 or (
        world_size > 8 and world_size % 8
    ):
        raise UnsupportedLayoutError(
            "HY4-A49B layout requires world_size in [1, 8] or a multiple of 8 "
            f"(whole 8-GPU nodes), got {world_size!r}"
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
        # One node runs ranks 0..7 locally; on a multi-node world each node
        # hosts 8 ranks, so the local rank is the global rank within its node.
        if local_rank != global_rank % 8 or not 0 <= global_rank < world_size:
            raise ParallelDeclarationError(
                "HyV4ParallelStrategyManager.__init__: invalid layout ranks "
                f"local={local_rank}, global={global_rank}, world={world_size}"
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
        parameter_server = getattr(loaded_model_config, "parameter_server", None)
        if not isinstance(parameter_server, (HyV4ParameterServer, PublishedWeights)):
            raise ValueError(
                "HyV4ParallelStrategyManager.__init__: loaded_model_config.parameter_server "
                "must provide the initializer's HY4 host weights"
            )

        self.server_layout = layout
        self.parameter_server = parameter_server
        self._decode_shard_size = shard_size
        self._decode_resident_count = resident
        self._device_skeleton = None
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
        prefill_mode = self.default_prefill_moe_mode()
        if key.prefill_moe_mode not in (None, prefill_mode):
            raise UnsupportedLayoutError(
                "HyV4ParallelStrategyManager.phase_enter: prefill_moe_mode "
                f"{key.prefill_moe_mode!r} conflicts with planned {prefill_mode!r}"
            )
        if key.phase == PHASE_PREFILL:
            config = self.configure_prefill()
        else:
            if self.world_size > 1 and ctx.comm is None:
                raise ValueError(
                    "HyV4ParallelStrategyManager.phase_enter: decode requires PhaseEnterContext.comm"
                )
            if type(ctx.max_num_seq) is not int or ctx.max_num_seq <= 0:
                raise ValueError(
                    "HyV4ParallelStrategyManager.phase_enter: decode requires positive "
                    "PhaseEnterContext.max_num_seq"
                )
            config = self.configure_decoding(ctx.max_num_seq, ctx.comm)

        instance = getattr(self, f"{key.phase}_instance")
        if instance is not None and (
            instance.key == key
            and config.padding_bsz == instance.config.padding_bsz
            and config.comm is instance.config.comm
        ):
            return instance.model, instance.weight_copy_task
        if self.prefill_instance is not None or self.decode_instance is not None:
            raise RuntimeError(
                "HyV4ParallelStrategyManager.phase_enter: retire the live phase "
                f"before building {key!r}"
            )

        weights = _PhaseWeights(self.parameter_server, self.core_engine)
        try:
            instance = self._assemble_phase(key, config, weights)
            self._materialize_phase(instance)
        except BaseException:
            weights.close()
            raise
        setattr(self, f"{key.phase}_instance", instance)
        self.model = instance.model
        self.weight_copy_task = instance.weight_copy_task
        return self.model, self.weight_copy_task

    def admit(self, key, ctx):
        instance = getattr(self, f"{key.phase}_instance")
        if instance is None or instance.key != key:
            raise RuntimeError(
                f"HyV4ParallelStrategyManager.admit: no live {key.phase} instance for {key!r}"
            )
        if len(set(ctx.uuids)) != len(ctx.uuids):
            raise ValueError("HyV4ParallelStrategyManager.admit: duplicate UUIDs in admission wave")
        if key.phase == PHASE_DECODE:
            rows = ctx.local_indices
            if rows is None:
                raise ValueError("HyV4ParallelStrategyManager.admit: decode requires local_indices")
            if any(type(row) is not int or row < 0 for row in rows) or len(set(rows)) != len(rows):
                raise ValueError(
                    "HyV4ParallelStrategyManager.admit: decode requires distinct nonnegative local_indices"
                )
            if len(rows) > min(len(ctx.uuids), instance.config.padding_bsz):
                raise ValueError(
                    "HyV4ParallelStrategyManager.admit: decode local_indices exceed "
                    "the admitted UUIDs or configured padding width"
                )

    def phase_exit(self, key, mode):
        if mode is ExitMode.SUSPEND:
            raise NotImplementedError(
                f"HyV4ParallelStrategyManager.phase_exit: {key.phase} suspend requires "
                "a resumable instance"
            )
        if mode is not ExitMode.RETIRE:
            raise ValueError(f"HyV4ParallelStrategyManager.phase_exit: unsupported mode {mode!r}")
        instance = getattr(self, f"{key.phase}_instance")
        if instance is None:
            return
        if instance.key != key:
            raise ValueError(
                f"HyV4ParallelStrategyManager.phase_exit: {key!r} differs from live {instance.key!r}"
            )
        setattr(self, f"{key.phase}_instance", None)
        self.model = None
        self.weight_copy_task = {}
        instance.weights.close()

    def holds_instance(self, phase: str) -> bool:
        if phase not in LAYOUT_PHASES:
            raise ValueError(f"HyV4ParallelStrategyManager.holds_instance: unsupported phase {phase!r}")
        # The worker uses a hold as evidence that it can suspend and resume.
        return False

    def default_prefill_moe_mode(self):
        return self.server_layout.prefill.moe.residency

    def set_prefill_moe_mode(self, mode):
        if mode != self.default_prefill_moe_mode():
            raise UnsupportedLayoutError(
                f"HyV4ParallelStrategyManager.set_prefill_moe_mode: prefill_moe_mode {mode!r} "
                "is unsupported"
            )

    def configure_prefill(self):
        rich = self.loaded_model_config
        return _PhaseConfig(
            self.server_layout.prefill, tuple(rich.indexer_types), rich.first_k_dense_replace,
            range(0), range(rich.n_routed_experts),
        )

    def configure_decoding(self, padding_bsz, comm):
        rich = self.loaded_model_config
        layout = self.server_layout.decode
        start = self.global_rank * self._decode_shard_size
        split = start + self._decode_resident_count
        return _PhaseConfig(
            layout, tuple(rich.indexer_types), rich.first_k_dense_replace,
            range(start, split), range(split, start + self._decode_shard_size),
            padding_bsz, comm,
        )

    def share_skeleton_on_device(self):
        if self._device_skeleton is not None:
            return
        if self.model is not None:
            raise RuntimeError(
                "HyV4ParallelStrategyManager.share_skeleton_on_device: share before phase_enter"
            )
        device = self._cuda_device("share_skeleton_on_device")
        self._device_skeleton = _copy_weights(self.parameter_server.skeleton_state_dict, device)

    def _cuda_device(self, operation):
        if not torch.cuda.is_available():
            raise NotImplementedError(
                f"HyV4ParallelStrategyManager.{operation}: CUDA is unavailable "
                "(device materialization)"
            )
        return torch.device("cuda", self.local_rank)

    def _assemble_phase(self, key, config, weights):
        rich = replace(self.loaded_model_config, phase=config.layout.phase)
        model = _build_skeleton(rich, _PhaseModel)
        task = {"attn": [], "routed_expert": [], "shared_expert": []}
        attn_resident = config.layout.attention.residency == RESIDENCY_RESIDENT
        shared_resident = config.layout.phase == PHASE_DECODE
        phase_experts = range(config.resident_experts.start, config.streamed_experts.stop)
        for i, (layer, indexer_type) in enumerate(
            zip(model.model.layers, config.indexer_types, strict=True)
        ):
            attn = HyV4AttnWrapper(
                layer.self_attn, i, weights, self.engine_config, rich, persistent=attn_resident,
            )
            attn.phase = config.layout.phase
            layer.self_attn = attn
            weights.acquire(attn.module_key)
            if not attn_resident:
                task["attn"].append(attn.module_key)
            if indexer_type == "full":
                weights.acquire(f"indexer_{i}")
            if i < config.first_k_dense_replace:
                continue
            experts = {}
            for expert_range, resident in (
                (config.resident_experts, True), (config.streamed_experts, False),
            ):
                for j in expert_range:
                    expert = self._assemble_expert(i, j, weights, rich, resident)
                    experts[str(j)] = expert
                    if not resident:
                        task["routed_expert"].append(expert.module_key)
            shared = self._assemble_expert(i, -1, weights, rich, shared_resident)
            if not shared_resident:
                task["shared_expert"].append(shared.module_key)
            layer.mlp = _PhaseMoE(
                layer.mlp.gate, shared, experts, phase=config.layout.phase,
                expert_range=phase_experts, comm=config.comm,
            )
        return _PhaseInstance(key, config, model.eval(), task, weights)

    def _assemble_expert(self, layer_idx, expert_idx, weights, rich, resident):
        # The skeleton's fused expert parameters have no individual submodules.
        # Both placements use the landed wrapper's per-key weight interface.
        expert = HyV4ExpertWrapper(
            None, layer_idx, expert_idx, weights, self.engine_config, rich,
        )
        expert.phase = rich.phase
        key = f"expert_{layer_idx}_{expert_idx}"
        host_weights = weights.acquire(key)
        if resident:
            weights.resident_experts[expert.module_key] = host_weights
        return expert

    def _materialize_phase(self, instance):
        device = self._cuda_device("phase_enter")
        model, weights = instance.model, instance.weights
        skeleton = self._device_skeleton
        if skeleton is None:
            host = self.parameter_server.skeleton_state_dict.copy()
            for i, indexer_type in enumerate(instance.config.indexer_types):
                if indexer_type == "full":
                    host.update({
                        f"model.layers.{i}.self_attn.indexer.{name}": tensor
                        for name, tensor in weights.host[f"indexer_{i}"].items()
                    })
            skeleton = _copy_weights(host, device)
        for name, tensor in skeleton.items():
            _bind_parameter(model, name.replace(".self_attn.", ".self_attn.module."), tensor)

        rich = model.config
        with torch.device(device):
            rotary = HyV4RotaryEmbedding(
                rich.qk_rope_head_dim, rich.max_position_embeddings, base=rich.rope_theta,
            )
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            attn.module.rotary_emb = rotary
            host_weights = weights.host[attn.module_key]
            if attn.persistent:
                parameters = _copy_weights(host_weights, device)
            else:
                # The wrapper swaps .data with the device lease at use time.
                parameters = {
                    name: torch.empty(0, device=device, dtype=_weight_dtype(name))
                    for name in host_weights
                }
            for name, tensor in parameters.items():
                _bind_parameter(model, f"model.layers.{i}.self_attn.module.{name}", tensor)
        weights.resident_experts = {
            key: _copy_weights(module_weights, device)
            for key, module_weights in weights.resident_experts.items()
        }

    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        if decode_buckets is not None:
            raise NotImplementedError(
                "HyV4ParallelStrategyManager.prewarm_decode_graphs: decode CUDA graph buckets "
                "are not implemented"
            )
        assert self.decode_prewarm_compiles_kernels is False, (
            "HY4 decode prewarm must not compile kernels"
        )


read_supported_layouts(HyV4ParallelStrategyManager)
