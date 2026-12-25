"""HY4-A49B phase assembly for the planner's layouts (C1, K5)."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
from torch import nn
from torch.distributed import ProcessGroup, ReduceOp

from batchgen.hardware.machine_family import FAMILY_SIGNATURES
from batchgen.distributed.utils import StatelessProcessGroup
from .multimodal import decode_positions, image_rows
from batchgen.models.wrappers import AttnWrapperBase, phase_state
from batchgen.contracts.parallel_declaration import (
    GRAPH_MODE_OFF,
    GROUP_DIVISOR,
    GROUP_WORLD,
    LAYOUT_PHASES,
    PHASE_DECODE,
    PHASE_PREFILL,
    RESIDENCY_PARTIAL,
    RESIDENCY_RESIDENT,
    RESIDENCY_STREAMED,
    SCHEME_DP,
    SCHEME_EP,
    SCHEME_TP,
    DecodeGraphDeclaration,
    LayoutSupport,
    ModuleSupport,
    ParallelDeclarationError,
    PhaseLayout,
    UnsupportedLayoutError,
    check_planned_server_layout,
    planned_resident_experts,
    read_supported_layouts,
)
from batchgen.contracts.phase_lifecycle import ExitMode, PhaseKey

from .config import HyV4Config
from .eplb import (
    build_rank_eplb_tables,
    load_fixed_eplb_plan,
    replicate_extra_expert_slots,
    validate_rank_eplb_tables,
    verify_fixed_eplb_plan_consistent,
)
from .fp8_moe import ExpertStack, grouped_moe, require_kernels
from .hy_v4_native import PublishedWeights
from .hy_v4_parameter_server import HyV4ParameterServer, _build_skeleton
from .model import (
    HyV4ForCausalLM,
    HyV4IndexerSelection,
    HyV4RotaryEmbedding,
    project_lm_head,
)
from .moe_tp_reshard import all_gather_rows, scatter_rows
from .serving_attn import bind_absorbed_kv_weights, bind_packed_qkv_gate_weight
from .tp_weight_sharding import (
    permute_indexer_tail_rope_to_front,
    shard_hy4_attn_tensor,
    shard_hy4_mlp_tensor,
    shard_hy4_vocab_tensor,
)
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


class _ResidentGateAdapter:
    """Adapt HyV4MoEGate ``(weights, indices)`` to ResidentEPMoELayer ``(indices, weights)``."""

    def __init__(self, gate):
        self._gate = gate

    def route_local_ep(self, tokens, **kwargs):
        return self._gate.route_local_ep(tokens, **kwargs)

    def __call__(self, hidden_states):
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        topk_weights, topk_indices = self._gate(x)
        return topk_indices, topk_weights


class _TPDenseMLPWrapper(nn.Module):
    """Wrap TP-sharded layer-0 dense HyV4MLP with intra-group all-reduce."""

    def __init__(self, mlp, tp_group):
        super().__init__()
        self.module = mlp
        self.tp_group = tp_group

    def forward(self, hidden_states):
        out = self.module(hidden_states)
        torch.distributed.all_reduce(out, group=self.tp_group)
        return out


class _PhaseMoE(nn.Module):
    """Install the router and per-key wrappers for the phase's planned shard."""

    def __init__(self, gate, shared_expert, experts, *, phase, expert_range, comm):
        super().__init__()
        num_experts = gate.weight.size(0)
        if phase not in LAYOUT_PHASES:
            raise ValueError(f"HyV4 MoE unsupported phase={phase!r}")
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
        self._resident_ep_moe = None
        self._eplb_shards = None
        self._eplb_layer_tables = None
        self.attn_tp_size = 1
        self.attn_tp_rank = 0
        self.attn_tp_group = None
        self._shared_tp_sharded = False
        self._streamed_fp8_stack = None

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

    def _forward_resident_ep_eplb(self, x_local: torch.Tensor) -> torch.Tensor:
        """Eager resident-EP MoE executing the active fixed EPLB placement.

        Uses the exact same ``(w13_full, w2_full)`` shards and per-layer
        ``(local_slot, replica_count, replica_rank)`` ownership tables as
        ``HyV4DecodeStepGraph``, so decode graph fallback (e.g., batch > max_bucket)
        never bypasses fixed EPLB onto canonical shards.
        """
        from batchgen.ops.moe.fused_moe_bf16_resident import (
            _MAX_GLOBAL_TOKENS,
            ResidentEPMoELayer,
        )
        from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16

        resident = self._resident_ep_moe
        resident.require_resident(
            f"resident-EP BF16 fixed-EPLB MoE forward (layer {resident.layer_idx})"
        )
        ntp = ResidentEPMoELayer.num_tokens_per_rank
        num_tokens, hidden_size = x_local.shape
        assert ntp is not None and ntp > 0, (
            "resident-EP decode requires the worker rank-count sync "
            "(PSM.set_num_tokens_per_rank) before the MoE forward"
        )
        assert num_tokens <= ntp, (
            f"local decode rows {num_tokens} exceed synced ntp {ntp}"
        )
        w13_eplb, w2_eplb = self._eplb_shards
        layer_tables = self._eplb_layer_tables

        def _run_chunk(padded: torch.Tensor) -> torch.Tensor:
            chunk_ntp = padded.shape[0]
            num_global = resident.world_size * chunk_ntp
            if resident.world_size == 1:
                all_tokens = padded
            else:
                all_tokens = padded.new_empty((num_global, hidden_size))
                with resident.comm.change_state(enable=True):
                    resident.comm.all_gather(all_tokens, padded)
            valid_mask = torch.ones((num_global,), dtype=torch.int32, device=all_tokens.device)
            masked_weight, local_ids = self.gate.route_local_ep(
                all_tokens,
                expert_start=resident.expert_start,
                num_local_experts=resident.num_local_experts,
                valid_mask=valid_mask,
                eplb_tables=layer_tables,
            )
            if resident.swiglu_limit is not None:
                partial = fused_moe_bf16(
                    all_tokens,
                    w13_eplb,
                    w2_eplb,
                    masked_weight,
                    local_ids,
                    swiglu_limit=resident.swiglu_limit,
                )
            else:
                partial = fused_moe_bf16(
                    all_tokens,
                    w13_eplb,
                    w2_eplb,
                    masked_weight,
                    local_ids,
                )
            if resident.world_size > 1:
                my_slice = partial.new_empty((chunk_ntp, hidden_size))
                with resident.comm.change_state(enable=True):
                    resident.comm.reduce_scatter(my_slice, partial, op=ReduceOp.SUM)
                return my_slice
            return partial

        num_global = resident.world_size * ntp
        if num_global <= _MAX_GLOBAL_TOKENS:
            padded = x_local.new_zeros((ntp, hidden_size))
            if num_tokens > 0:
                padded[:num_tokens].copy_(x_local)
            return _run_chunk(padded)[:num_tokens]

        chunk_ntp = max(1, _MAX_GLOBAL_TOKENS // resident.world_size)
        out = x_local.new_empty((num_tokens, hidden_size))
        for start in range(0, ntp, chunk_ntp):
            end = min(start + chunk_ntp, ntp)
            cur_ntp = end - start
            padded = x_local.new_zeros((cur_ntp, hidden_size))
            valid_end = min(end, num_tokens)
            if valid_end > start:
                padded[: valid_end - start].copy_(x_local[start:valid_end])
            chunk_out = _run_chunk(padded)
            if valid_end > start:
                out[start:valid_end].copy_(chunk_out[: valid_end - start])
        return out

    def _forward_resident_ep(self, hidden_states):
        if (self._eplb_shards is None) != (self._eplb_layer_tables is None):
            raise RuntimeError(
                "HyV4 _PhaseMoE: inconsistent EPLB state (_eplb_shards vs _eplb_layer_tables)"
            )
        resident = self._resident_ep_moe
        use_eplb = self._eplb_layer_tables is not None
        gate_adapter = None if use_eplb else _ResidentGateAdapter(self.gate)
        tp_size = self.attn_tp_size
        if tp_size > 1:
            x_local = scatter_rows(hidden_states, tp_size, self.attn_tp_rank)
            routed_local = (
                self._forward_resident_ep_eplb(x_local)
                if use_eplb
                else resident.forward(x_local, gate_adapter)
            )
            routed = all_gather_rows(
                routed_local,
                hidden_states.size(0),
                tp_size,
                self.attn_tp_rank,
                self.attn_tp_group,
            )
        else:
            routed = (
                self._forward_resident_ep_eplb(hidden_states)
                if use_eplb
                else resident.forward(hidden_states, gate_adapter)
            )
        shared = self.shared_expert(hidden_states)
        if self._shared_tp_sharded:
            torch.distributed.all_reduce(shared, group=self.attn_tp_group)
        return routed + shared

    def _forward_serving(self, hidden_states):
        num_experts, hidden_size = self.gate.weight.shape
        if hidden_states.size(1) != hidden_size:
            raise ValueError(f"HyV4 MoE hidden_states must have hidden size {hidden_size}")
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(f"HyV4 MoE unsupported hidden_states.dtype={hidden_states.dtype}")
        if self._resident_ep_moe is not None:
            return self._forward_resident_ep(hidden_states)
        if self._streamed_fp8_stack is not None:
            # Consume in producer order. Each D2D copy completes before the
            # release event permits reuse of this expert's transfer slot.
            for slot, expert in enumerate(self.experts.values()):
                tensors = expert.load_weights(expert.module_key)
                try:
                    self._streamed_fp8_stack.copy_expert(slot, tensors)
                finally:
                    expert.core_engine.free_weights_buffer_async(expert.module_key)
            weights, ids = self.gate.route_local_ep(hidden_states, expert_start=0,
                                                  num_local_experts=num_experts)
            routed = grouped_moe(self._streamed_fp8_stack, hidden_states, weights, ids,
                                 swiglu_limit=self.shared_expert.model_config.swiglu_limit,
                                 total_experts=num_experts)
            shared = self.shared_expert(hidden_states)
            if self._shared_tp_sharded:
                torch.distributed.all_reduce(shared, group=self.attn_tp_group)
            return routed + shared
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
    """Expose padded/packed prefill and one-token-per-sequence paged decode."""

    def _image_inputs(self, input_ids, multimodal_inputs, token_types, position_ids=None):
        if multimodal_inputs is None:
            if token_types is not None:
                raise ValueError("Image token types require multimodal inputs")
            return {}
        ps = self.model.layers[0].self_attn.phase_state
        positions = ps.position_ids if position_ids is None else position_ids
        if positions is None:
            positions = torch.arange(input_ids.numel(), device=input_ids.device)
        lengths = ps.prepack_seq_lengths if ps.prepack_mode else [input_ids.numel()]
        embeds = self.model.embed_tokens(input_ids.reshape(-1))
        rope = image_rows(getattr(self, "vit", None), embeds, input_ids, token_types,
                          positions, lengths, multimodal_inputs)
        return dict(inputs_embeds=embeds, rope_positions=rope)

    def forward(self, input_ids, attention_mask=None, position_ids=None, *, use_cache=False,
                multimodal_inputs=None, token_types=None):
        attn = self.model.layers[0].self_attn
        if use_cache:
            raise NotImplementedError("HyV4 forward does not support use_cache=True")
        if attn.uses_paged_decode:
            if input_ids.ndim != 2 or input_ids.size(1) != 1:
                raise NotImplementedError("HyV4 paged decode requires input_ids shaped [batch, 1]")
            ps = attn.phase_state
            rope = None
            if getattr(self, "mrope_deltas", None):
                physical = ps.position_ids if position_ids is None else position_ids
                rope = decode_positions(self, physical[:, 0], ps.cur_batch)
            logits = super().forward(input_ids, attention_mask=attention_mask,
                                     position_ids=position_ids, rope_positions=rope)
            return SimpleNamespace(logits=logits.unsqueeze(1))
        images = self._image_inputs(input_ids, multimodal_inputs, token_types, position_ids)
        if attn.phase_state.prepack_mode and getattr(attn, "serving_fast_path", False):
            # Packed variable-length serving prefill: input_ids is [1, T] or [T].
            logits = super().forward(input_ids, attention_mask=None, position_ids=position_ids, **images)
            return SimpleNamespace(logits=logits.unsqueeze(0))
        attn.require_eager_layout()
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.size(1) == 0:
            raise ValueError("HyV4 eager forward requires input_ids shaped [1, tokens]")
        if attention_mask is not None and not attention_mask.is_floating_point():
            if attention_mask.shape != input_ids.shape:
                raise ValueError("HyV4 eager padding attention_mask must match input_ids")
            tokens = input_ids.size(1)
            mask = self.model.embed_tokens.weight.new_full((tokens, tokens), float("-inf"))
            mask.triu_(1)
            attention_mask = mask.masked_fill(~attention_mask.bool(), float("-inf"))
        logits = super().forward(input_ids, attention_mask=attention_mask, position_ids=position_ids, **images)
        ps = attn.phase_state
        if ps.phase == PHASE_PREFILL and ps.host_paged_kv_worker_view is not None:
            # The worker samples the last row. Drop logits for right padding.
            logits = logits[:attn.serving_prefill_length(input_ids.size(1))]
        return SimpleNamespace(logits=logits.unsqueeze(0))

    def run_prefill_model_pass(self, input_ids, tail_rows, *, layer_probe=None,
                               multimodal_inputs=None, token_types=None):
        """Model-owned packed prefill pass preserving iHC carrier, shared DSA selection, and fp32 lm_head."""
        images = self._image_inputs(input_ids, multimodal_inputs, token_types)
        hidden_states = images.get("inputs_embeds")
        if hidden_states is None:
            hidden_states = self.model.embed_tokens(input_ids.reshape(-1))
        from batchgen.models.attention_plans import prepare_mla_prefill
        prepare_mla_prefill(self.model, device=hidden_states.device, dtype=hidden_states.dtype)

        indexer_selection = HyV4IndexerSelection(rope_positions=images.get("rope_positions"))
        for layer_idx, layer in enumerate(self.model.layers):
            hidden_states = layer(
                hidden_states,
                attention_mask=None,
                position_ids=None,
                indexer_selection=indexer_selection,
            )
            if layer_probe is not None:
                layer_probe(layer_idx, layer, None)
        if tail_rows is None:
            return None
        tail_carrier = hidden_states.index_select(0, tail_rows)
        last_hidden = self.model.norm(self.model.hc_head(tail_carrier))
        return project_lm_head(
            self.lm_head, last_hidden, enable_fp32=bool(self.config.enable_lm_head_fp32)
        ).float()


@dataclass
class _PhaseInstance:
    key: PhaseKey
    config: _PhaseConfig
    model: HyV4ForCausalLM
    weight_copy_task: dict[str, list[str]]
    weights: _PhaseWeights


def _weight_dtype(name, source_dtype=None):
    if name.endswith(".weight_scale_inv"):
        return torch.float32
    if source_dtype == torch.float8_e4m3fn:
        return source_dtype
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
            dtype=(tensor.dtype if ".indexer.k_norm." in name or name.startswith("model.dfly_layers.")
                   else _weight_dtype(name, tensor.dtype)),
        )
        for name, tensor in weights.items()
        if not name.startswith("vit.")
    }


def _bind_parameter(model, name, tensor):
    parent, leaf = name.rsplit(".", 1)
    model.get_submodule(parent).register_parameter(leaf, nn.Parameter(tensor, requires_grad=False))


def resolve_decode_expert_split(config, ep_config, world_size):
    """Resolve the shard size and resident count for the host plan.

    The EP split is global. Node geometry is checked by the phase planner.
    """
    if type(world_size) is not int or world_size < 1 or (
        world_size > 8 and world_size % 8
    ):
        raise UnsupportedLayoutError(
            "HY4-A49B layout requires world_size in [1, 8] or a multiple of 8 "
            f"for world EP, got {world_size!r}"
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


class HyV4WorkerDiagnostics:
    """Required worker hooks for HY4 models without optional trace producers."""

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        return None

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        return None

    def legacy_decode_uses_mask_position_ids(self) -> bool:
        return False

    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        return None

    def emit_prefill_profile_log(
        self, profile_topk, rank, local_rank, core_engine, weight_passes
    ) -> None:
        return None

    def on_decode_step_metadata(self, cache_seqlens, index_topk) -> None:
        return None

    def on_decode_step_empty(self) -> None:
        return None

    def on_decode_round_cleanup(self) -> None:
        return None

    def log_prefill_timing(self) -> None:
        return None

    def log_decode_timing(self) -> None:
        return None


class HyV4ParallelStrategyManager(HyV4WorkerDiagnostics):

    # Prefill supports DP-streamed (default) as well as intra-node TP attention
    # with streamed DP or world-EP resident MoE. Decode supports DP or TP
    # attention with world-EP MoE (resident or partial).
    SUPPORTED_LAYOUTS = {
        PHASE_PREFILL: (
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)),
                ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR),
                ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
        ),
        PHASE_DECODE: (
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT, RESIDENCY_PARTIAL), GROUP_WORLD),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT, RESIDENCY_PARTIAL), GROUP_WORLD),
            ),
        ),
    }
    SUPPORTED_FAMILIES = tuple(
        sig.family for sig in FAMILY_SIGNATURES
        if sig.compute_capabilities <= {(9, 0), (12, 0)}
    )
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
        *,
        load_dfly=False,
    ):
        basic = engine_config.Basic_Config
        layout = basic.server_layout
        check_planned_server_layout(type(self), layout, world_size)
        if (basic.world_size, basic.rank) != (world_size, global_rank):
            raise ParallelDeclarationError(
                "HyV4ParallelStrategyManager.__init__: planned world/rank "
                f"{basic.world_size}/{basic.rank} differs from worker {world_size}/{global_rank}"
            )
        local_world_size = getattr(basic, "local_world_size", world_size)
        if not 0 <= global_rank < world_size or local_rank != global_rank % local_world_size:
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
        if load_dfly and not parameter_server.load_dfly:
            raise ValueError("native DFly requires initializer-published draft weights")
        self.parameter_server = parameter_server
        self._decode_shard_size = shard_size
        self._decode_resident_count = resident
        self._device_skeleton = None
        self.loaded_model_config = loaded_model_config
        self.decode_prewarm_compiles_kernels = (
            getattr(loaded_model_config, "quantization", "bf16") == "fp8"
        )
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
        self._attn_tp_groups = {}
        self._dp_groups = {}
        self._world_gloo_group = None
        self._resident_ep_shards = {}
        self._fp8_resident_stacks = {}
        self._resident_ep_built = False
        self._decode_eplb_mode = str(getattr(basic, "decode_eplb_mode", "off") or "off")
        self._decode_eplb_map = getattr(basic, "decode_eplb_map", None)
        self._decode_eplb_plan = None
        self._decode_eplb_shards = {}
        self._decode_eplb_tables = None
        self._decode_eplb_digest_verified = False
        if self.decode_prewarm_compiles_kernels and self._decode_eplb_mode == "fixed":
            raise UnsupportedLayoutError("HY4 FP8 fixed expert replication is unsupported")
        if self._decode_eplb_mode == "fixed":
            if not self._can_persist_phase_instances():
                raise UnsupportedLayoutError(
                    "HyV4ParallelStrategyManager.__init__: --decode-eplb-mode fixed "
                    "requires the persistent resident attention+MoE decode-graph layout "
                    f"(prefill={layout.prefill}, decode={layout.decode})"
                )
            self._decode_eplb_plan = load_fixed_eplb_plan(
                self._decode_eplb_map,
                num_hidden_layers=loaded_model_config.num_hidden_layers,
                first_k_dense_replace=loaded_model_config.first_k_dense_replace,
                num_logical_experts=loaded_model_config.n_routed_experts,
                world_size=world_size,
            )
        elif self._decode_eplb_mode != "off":
            raise ValueError(
                "HyV4ParallelStrategyManager.__init__: unsupported "
                f"decode_eplb_mode={self._decode_eplb_mode!r}"
            )
        self._shared_attn_gpu = {}
        self._shared_expert_gpu = {}
        self._shared_dense_mlp_gpu = {}
        self._shared_lm_head_gpu = {}
        self._shared_indexer_gpu = None
        self._active_phase = None
        self._decode_graph = None
        self._synced_max_group_batch = None
        self._boundary_generation = 0
        self._comm = None
        self._last_decode_comm = None
        self.attn_tp_size = int(layout.decode.attention.group_size)

    def _can_persist_phase_instances(self) -> bool:
        return bool(
            self.server_layout.prefill.attention.residency == RESIDENCY_RESIDENT
            and self.server_layout.decode.attention.residency == RESIDENCY_RESIDENT
            and self.server_layout.prefill.moe.residency == RESIDENCY_RESIDENT
            and self.server_layout.decode.moe.residency == RESIDENCY_RESIDENT
        )

    @property
    def decode_experts_resident(self) -> bool:
        return bool(self._resident_ep_built and self._active_phase == PHASE_DECODE)

    @property
    def decode_graphs_persist_across_suspend(self) -> bool:
        return bool(
            self._decode_graph is not None and self.holds_instance(PHASE_DECODE)
        )

    @property
    def verify_graphs_requested(self) -> bool:
        return self._decode_graph is not None and self._decode_graph.verify_enabled

    @property
    def has_captured_verify_graphs(self) -> bool:
        return self.verify_graphs_requested and self._decode_graph.ladder_captured

    def release_verify_graphs(self) -> None:
        if self._decode_graph is not None:
            self._decode_graph.release()
            self._decode_graph = None

    def decode_step_graph(self):
        return self._decode_graph

    def set_comm(self, comm) -> None:
        self._comm = comm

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
            config = self.configure_prefill(ctx.comm)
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
            self._last_decode_comm = ctx.comm
            config = self.configure_decoding(ctx.max_num_seq, ctx.comm)

        instance = getattr(self, f"{key.phase}_instance")
        can_persist = self._can_persist_phase_instances()
        if instance is not None:
            same_key = instance.key == key
            same_comm = (
                config.comm is instance.config.comm
                or (key.phase == PHASE_PREFILL and config.comm is None)
            )
            if can_persist and same_key and same_comm:
                if (
                    key.phase == PHASE_DECODE
                    and config.padding_bsz is not None
                    and instance.config.padding_bsz is not None
                    and config.padding_bsz > instance.config.padding_bsz
                ):
                    instance = _PhaseInstance(
                        instance.key,
                        replace(instance.config, padding_bsz=config.padding_bsz),
                        instance.model,
                        instance.weight_copy_task,
                        instance.weights,
                    )
                    setattr(self, f"{key.phase}_instance", instance)
                self.model = instance.model
                self.weight_copy_task = instance.weight_copy_task
                self._active_phase = key.phase
                self._bind_active_attn_tp(int(instance.config.layout.attention.group_size))
                return instance.model, instance.weight_copy_task
            if (
                same_key
                and config.padding_bsz == instance.config.padding_bsz
                and config.comm is instance.config.comm
            ):
                self._active_phase = key.phase
                self._bind_active_attn_tp(int(instance.config.layout.attention.group_size))
                return instance.model, instance.weight_copy_task
        if self._active_phase is not None or (
            not can_persist
            and (self.prefill_instance is not None or self.decode_instance is not None)
        ):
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
        self._active_phase = key.phase
        if (
            key.phase == PHASE_DECODE
            and (can_persist or self.decode_prewarm_compiles_kernels)
            and self._resident_ep_built
            and self._decode_graph is None
        ):
            from .decode_cuda_graph import HyV4DecodeStepGraph, verify_graph_buckets

            tp_size = int(config.layout.attention.group_size)
            tp_rank = self.global_rank % tp_size
            tp_group = self._ensure_attn_tp_group(tp_size) if tp_size > 1 else None
            dp_group, dp_gloo_group = self._ensure_dp_groups(tp_size)
            world_gloo_group = self._ensure_world_gloo_group()
            shared_w = {}
            for i in range(config.first_k_dense_replace, len(instance.model.model.layers)):
                sw = instance.weights.resident_experts[f"shared_expert_{i}"]
                shared_w[i] = (
                    sw["gate_proj.weight"],
                    sw["up_proj.weight"],
                    sw["down_proj.weight"],
                )
            max_ctx = int(
                getattr(
                    self.engine_config.GPU_Buffer_Config,
                    "max_context_length",
                    self.loaded_model_config.max_position_embeddings,
                )
            )
            dfly = self.loaded_model_config.dfly_config if getattr(self.parameter_server, "load_dfly", False) else None
            from batchgen.speculative.algorithms.mtp import HyV4DflyConfig

            # Use the checkpoint and the native head's declared defaults for
            # every captured property; layer count is not a tap declaration.
            verify_width = (dfly.get("dfly_block_size", HyV4DflyConfig.dfly_block_size)
                            if dfly is not None else 1)
            capture_layers = (tuple(dfly.get("hidden_state_layers", HyV4DflyConfig.hidden_state_layers))
                              if dfly is not None else ())
            collapse_ihc = not (dfly or {}).get("dfly_enable_ihc", HyV4DflyConfig.dfly_enable_ihc)
            topk_layers = (tuple(dfly.get("dfly_target_index_layer", HyV4DflyConfig.dfly_target_index_layer))
                           if dfly is not None else None)
            self._decode_graph = HyV4DecodeStepGraph(
                instance.model,
                self.loaded_model_config,
                device=self._cuda_device("decode_step_graph"),
                rank=self.global_rank,
                world_size=self.world_size,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=tp_group,
                dp_group=dp_group,
                dp_gloo_group=dp_gloo_group,
                world_gloo_group=world_gloo_group,
                max_context_length=max_ctx,
                shared_expert_weights=shared_w,
                eplb_shards=getattr(self, "_decode_eplb_shards", None) or None,
                eplb_tables=getattr(self, "_decode_eplb_tables", None),
                buckets=(verify_graph_buckets(ctx.max_num_seq, verify_width, tp_size)
                         if dfly is not None else None),
                verify_max_width=verify_width,
                capture_layer_indices=capture_layers,
                capture_collapse_ihc=collapse_ihc,
                topk_output_layers=topk_layers,
            )
            if hasattr(self._decode_graph, "set_synced_max_group_batch"):
                self._decode_graph.set_synced_max_group_batch(
                    getattr(self, "_synced_max_group_batch", None),
                    generation=getattr(self, "_boundary_generation", 0),
                )
            instance.model._decode_step_graph = self._decode_graph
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
            if not self._can_persist_phase_instances():
                raise NotImplementedError(
                    f"HyV4ParallelStrategyManager.phase_exit: {key.phase} suspend requires "
                    "a resumable instance"
                )
            instance = getattr(self, f"{key.phase}_instance")
            if instance is None or instance.key != key:
                raise ValueError(
                    f"HyV4ParallelStrategyManager.phase_exit: {key!r} has no matching live instance"
                )
            self._active_phase = None
            return
        if mode is not ExitMode.RETIRE:
            raise ValueError(f"HyV4ParallelStrategyManager.phase_exit: unsupported mode {mode!r}")
        instance = getattr(self, f"{key.phase}_instance")
        if instance is None:
            return
        if instance.key != key:
            raise ValueError(
                f"HyV4ParallelStrategyManager.phase_exit: {key!r} differs from live {instance.key!r}"
            )
        if key.phase == PHASE_DECODE:
            self.release_verify_graphs()
        setattr(self, f"{key.phase}_instance", None)
        self.model = None
        self.weight_copy_task = {}
        if self._active_phase == key.phase:
            self._active_phase = None
        instance.weights.close()
        if self._fp8_resident_stacks and not self._can_persist_phase_instances():
            self._fp8_resident_stacks.clear()
            self._resident_ep_built = False

    def holds_instance(self, phase: str) -> bool:
        if phase not in LAYOUT_PHASES:
            raise ValueError(f"HyV4ParallelStrategyManager.holds_instance: unsupported phase {phase!r}")
        instance = getattr(self, f"{phase}_instance")
        if instance is None:
            return False
        return self._can_persist_phase_instances()

    def default_prefill_moe_mode(self):
        if self.server_layout.prefill.moe.residency == RESIDENCY_RESIDENT:
            return "resident_ep"
        return self.server_layout.prefill.moe.residency

    def set_prefill_moe_mode(self, mode):
        if mode != self.default_prefill_moe_mode():
            raise UnsupportedLayoutError(
                f"HyV4ParallelStrategyManager.set_prefill_moe_mode: prefill_moe_mode {mode!r} "
                "is unsupported"
            )

    def prefill_uses_resident_ep(self) -> bool:
        return self.default_prefill_moe_mode() == "resident_ep"

    def supports_group_pool_prefill(self) -> bool:
        """Every rank in an attention-TP serve group runs the identical pool wave."""
        return True

    def supports_resident_ep_pool_prefill(self) -> bool:
        """HY4 resident-EP prefill synchronizes per-chunk token counts and pads passes."""
        return True

    def supports_decode_eplb(self) -> bool:
        """HY4 supports opt-in fixed decode EPLB (--decode-eplb-mode fixed)."""
        return True

    def set_num_tokens_per_rank(self, num_tokens_per_rank: int) -> None:
        from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer

        ResidentEPMoELayer.set_num_tokens_per_rank(num_tokens_per_rank)
        # Worker calls this before set_rank_token_counts at each boundary.
        self._boundary_generation = getattr(self, "_boundary_generation", 0) + 1
        self._synced_max_group_batch = None
        if self._decode_graph is not None:
            self._decode_graph.verify_group_tokens = num_tokens_per_rank * self._decode_graph.tp_size
            if hasattr(self._decode_graph, "set_synced_max_group_batch"):
                self._decode_graph.set_synced_max_group_batch(
                    None, generation=self._boundary_generation
                )

    def set_rank_token_counts(self, all_rank_counts: torch.Tensor) -> None:
        """Cache the exact group maximum once at the scheduling boundary."""
        if (all_rank_counts.ndim != 1 or all_rank_counts.numel() != self.world_size
                or all_rank_counts.dtype not in (torch.int32, torch.int64)):
            raise ValueError("HyV4ParallelStrategyManager: invalid rank token counts")
        if int(all_rank_counts.min().item()) < 0:
            raise ValueError("HyV4ParallelStrategyManager: negative rank token count")
        max_group_batch = int(all_rank_counts.max().item())
        self._boundary_generation = getattr(self, "_boundary_generation", 0) + 1
        self._synced_max_group_batch = max_group_batch
        if self._decode_graph is not None:
            self._decode_graph.set_synced_max_group_batch(
                max_group_batch, generation=self._boundary_generation
            )

    def prepare_resident_ep_prefill_output(self, num_global: int) -> None:
        # BF16 ResidentEPMoELayer allocates per-step buffers directly; hook exists
        # for worker prefill_engine.py resident_ep contract symmetry.
        del num_global

    def run_resident_ep_collective_only_prefill(self) -> None:
        if not self._resident_ep_built or self.model is None:
            raise RuntimeError(
                "HY4 resident-EP collective-only prefill requires resident shards"
            )
        device = self._cuda_device("run_resident_ep_collective_only_prefill")
        empty = torch.empty(
            (0, int(self.loaded_model_config.hidden_size)),
            dtype=torch.bfloat16,
            device=device,
        )
        for layer in self.model.model.layers:
            moe = getattr(layer, "mlp", None)
            resident = getattr(moe, "_resident_ep_moe", None)
            if resident is None:
                continue
            resident.forward(empty, _ResidentGateAdapter(moe.gate))

    def _ensure_attn_tp_group(self, tp_size: int):
        if tp_size <= 1:
            return None
        if tp_size in self._attn_tp_groups:
            return self._attn_tp_groups[tp_size]
        import torch.distributed as dist

        my_group = None
        for start in range(0, self.world_size, tp_size):
            ranks = list(range(start, start + tp_size))
            grp = dist.new_group(ranks=ranks)
            if self.global_rank in ranks:
                my_group = grp
        self._attn_tp_groups[tp_size] = my_group
        return my_group

    def _ensure_dp_groups(self, tp_size: int):
        dp_size = self.world_size // max(1, tp_size)
        if dp_size <= 1:
            return None, None
        if tp_size in self._dp_groups:
            return self._dp_groups[tp_size]
        import torch.distributed as dist

        my_nccl = None
        my_gloo = None
        for t in range(tp_size):
            ranks = [g * tp_size + t for g in range(dp_size)]
            grp_nccl = dist.new_group(ranks=ranks)
            grp_gloo = dist.new_group(ranks=ranks, backend="gloo")
            if self.global_rank in ranks:
                my_nccl = grp_nccl
                my_gloo = grp_gloo
        self._dp_groups[tp_size] = (my_nccl, my_gloo)
        return my_nccl, my_gloo

    def _ensure_world_gloo_group(self):
        if self.world_size <= 1:
            return None
        cached = getattr(self, "_world_gloo_group", None)
        if cached is not None:
            return cached
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return None
        self._world_gloo_group = dist.new_group(
            ranks=list(range(self.world_size)),
            backend="gloo",
        )
        return self._world_gloo_group

    def configure_prefill(self, comm=None):
        rich = self.loaded_model_config
        layout = self.server_layout.prefill
        if layout.moe.residency == RESIDENCY_RESIDENT:
            start = self.global_rank * self._decode_shard_size
            stop = start + self._decode_shard_size
            resolved_comm = (
                comm
                if comm is not None
                else (self._comm if self._comm is not None else self._last_decode_comm)
            )
            return _PhaseConfig(
                layout,
                tuple(rich.indexer_types),
                rich.first_k_dense_replace,
                range(start, stop),
                range(stop, stop),
                comm=resolved_comm,
            )
        return _PhaseConfig(
            layout, tuple(rich.indexer_types), rich.first_k_dense_replace,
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
        model = _build_skeleton(rich, _PhaseModel, include_vision=rich.phase == PHASE_PREFILL)
        task = {"attn": [], "routed_expert": [], "shared_expert": []}
        attn_resident = config.layout.attention.residency == RESIDENCY_RESIDENT
        shared_resident = (
            config.layout.phase == PHASE_DECODE
            or config.layout.moe.residency == RESIDENCY_RESIDENT
        )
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
                task.setdefault(attn.module_type, []).append(attn.module_key)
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
        # Both placements use the landed wrapper's canonical module_key
        # (routed_expert_<l>_<i> / shared_expert_<l>), matching both local and
        # distributed host-weight stores.
        expert = HyV4ExpertWrapper(
            None, layer_idx, expert_idx, weights, self.engine_config, rich,
        )
        expert.phase = rich.phase
        if rich.quantization == "fp8" and expert_idx >= 0 and not resident:
            # A remote distributed expert can only be leased by the copy queue.
            return expert
        host_weights = weights.acquire(expert.module_key)
        if resident:
            weights.resident_experts[expert.module_key] = host_weights
        return expert

    def _bind_active_attn_tp(self, tp_size: int):
        tp_group = self._ensure_attn_tp_group(tp_size) if tp_size > 1 else None
        self.attn_tp_size = tp_size
        self.attn_tp_group = tp_group
        return tp_group

    def _materialize_phase(self, instance):
        device = self._cuda_device("phase_enter")
        model, weights = instance.model, instance.weights
        config = instance.config
        tp_size = int(config.layout.attention.group_size)
        tp_rank = self.global_rank % tp_size
        tp_group = self._bind_active_attn_tp(tp_size)

        fp8 = model.config.quantization == "fp8"
        use_resident_ep = (
            device.type == "cuda"
            and config.layout.moe.scheme == SCHEME_EP
            and config.layout.moe.residency == RESIDENCY_RESIDENT
            and len(config.streamed_experts) == 0
            and (config.comm is not None or (fp8 and self.world_size == 1))
        )
        if fp8:
            sm120 = self.engine_config.Basic_Config.gpu_arch == "sm120"
            expected = (12, 0) if sm120 else (9, 0)
            if device.type != "cuda" or torch.cuda.get_device_capability(device) != expected:
                raise RuntimeError(f"HY4 FP8 layout requires CUDA capability {expected}")
            if sm120:
                require_kernels(major=12)
            else:
                require_kernels()
            if not use_resident_ep and (
                config.layout.phase == PHASE_DECODE or config.layout.moe.residency == RESIDENCY_RESIDENT
            ):
                raise UnsupportedLayoutError("HY4 FP8 resident EP requires local expert weights and an EP communicator")
        use_serving_fast_path = (
            device.type == "cuda"
            and (fp8 or tp_size > 1 or use_resident_ep or config.layout.phase == PHASE_DECODE)
        )

        skeleton = self._device_skeleton
        if skeleton is None:
            skeleton = _copy_weights(self.parameter_server.skeleton_state_dict, device)
        else:
            skeleton = dict(skeleton)
        if hasattr(model, "vit"):
            # The tower is replicated only for prefill. Its attention is never TP-wrapped.
            host = self.parameter_server.skeleton_state_dict
            model.vit.load_hf_weights({
                name: tensor.to(device=device)
                for name, tensor in host.items() if name.startswith("vit.")
            }, assign=True)
        if use_serving_fast_path and self._shared_indexer_gpu is not None:
            skeleton.update(self._shared_indexer_gpu)
        else:
            indexer_gpu = {}
            for i, indexer_type in enumerate(config.indexer_types):
                if indexer_type == "full":
                    for idx_name, idx_tensor in weights.host[f"indexer_{i}"].items():
                        key = f"model.layers.{i}.self_attn.indexer.{idx_name}"
                        t_gpu = skeleton.get(key)
                        if t_gpu is None:
                            t_gpu = idx_tensor.to(device=device, non_blocking=True)
                        if use_serving_fast_path:
                            t_gpu = permute_indexer_tail_rope_to_front(
                                t_gpu,
                                idx_name,
                                index_head_dim=model.config.index_head_dim,
                                rope_dim=model.config.qk_rope_head_dim,
                            )
                        indexer_gpu[key] = t_gpu
                        skeleton[key] = t_gpu
            if use_serving_fast_path:
                self._shared_indexer_gpu = indexer_gpu

        tp_key = (tp_size, tp_rank)
        dense_mlp_cache = self._shared_dense_mlp_gpu.get(tp_key)
        if tp_size > 1 and dense_mlp_cache is None:
            dense_mlp_cache = {}
        rich = model.config
        dfly_weights = {} if self.parameter_server.load_dfly else None
        for name, tensor in skeleton.items():
            if name.startswith("model.dfly_layers."):
                if dfly_weights is None:
                    raise ValueError("HY4 resident DFly weights require load_dfly=True")
                dfly_weights[name] = tensor
                continue
            if name == "lm_head.weight":
                weight_vocab = int(tensor.shape[0])
                if weight_vocab != rich.vocab_size:
                    raise ValueError(
                        f"lm_head.weight vocab rows ({weight_vocab}) != config.vocab_size ({rich.vocab_size})"
                    )
                if tp_size > 1:
                    if tp_key not in self._shared_lm_head_gpu:
                        shard, _ = shard_hy4_vocab_tensor(tensor, tp_size, tp_rank)
                        self._shared_lm_head_gpu[tp_key] = shard
                    tensor = self._shared_lm_head_gpu[tp_key]
                model.lm_head._tp_vocab_size = weight_vocab
                model.lm_head._tp_rank = tp_rank
                model.lm_head._tp_size = tp_size
                model.lm_head._tp_group = tp_group
                model.lm_head.out_features = tensor.shape[0]
            # TP-shard layer-0 dense MLP on device when attn_tp_size > 1.
            if tp_size > 1 and name.startswith("model.layers.0.mlp."):
                if name in dense_mlp_cache:
                    tensor = dense_mlp_cache[name]
                else:
                    leaf = name.removeprefix("model.layers.0.mlp.")
                    tensor = shard_hy4_mlp_tensor(tensor, leaf, tp_size, tp_rank)
                    dense_mlp_cache[name] = tensor
            _bind_parameter(model, name.replace(".self_attn.", ".self_attn.module."), tensor)
        if dfly_weights is not None:
            model.bind_dfly_state_dict(dfly_weights)
        if tp_size > 1 and dense_mlp_cache is not None:
            self._shared_dense_mlp_gpu[tp_key] = dense_mlp_cache

        if tp_size > 1 and config.first_k_dense_replace > 0:
            for dense_idx in range(config.first_k_dense_replace):
                model.model.layers[dense_idx].mlp = _TPDenseMLPWrapper(
                    model.model.layers[dense_idx].mlp, tp_group
                )

        with torch.device(device):
            rotary = HyV4RotaryEmbedding(
                rich.qk_rope_head_dim, rich.max_position_embeddings, base=rich.rope_theta,
            )
        cached_attn = self._shared_attn_gpu.get(tp_key)
        build_attn_cache = cached_attn is None and all(
            layer.self_attn.persistent for layer in model.model.layers
        )
        if build_attn_cache:
            cached_attn = []
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            attn.module.rotary_emb = rotary
            attn.module.num_heads = rich.num_attention_heads // tp_size
            attn.module.attn_tp_size = tp_size
            attn.module.attn_tp_rank = tp_rank
            attn.module.attn_tp_group = tp_group
            attn.serving_fast_path = use_serving_fast_path
            attn.indexer_rope_permuted = use_serving_fast_path

            host_weights = weights.host[attn.module_key]
            if attn.persistent:
                if cached_attn is not None and not build_attn_cache:
                    parameters = cached_attn[i]
                else:
                    if tp_size > 1:
                        sharded = {
                            name: shard_hy4_attn_tensor(t, name, tp_size, tp_rank)
                            for name, t in host_weights.items()
                        }
                        parameters = _copy_weights(sharded, device)
                    else:
                        parameters = _copy_weights(host_weights, device)
                    if build_attn_cache:
                        cached_attn.append(parameters)
            else:
                # The wrapper swaps .data with the device lease at use time.
                parameters = {
                    name: torch.empty(0, device=device, dtype=_weight_dtype(name, tensor.dtype))
                    for name, tensor in host_weights.items()
                }
            for name, tensor in parameters.items():
                _bind_parameter(model, f"model.layers.{i}.self_attn.module.{name}", tensor)
            if attn.persistent and use_serving_fast_path:
                bind_absorbed_kv_weights(attn.module)
                bind_packed_qkv_gate_weight(attn.module)
                if build_attn_cache:
                    parameters["q_a_proj.weight"] = attn.module.q_a_proj.weight.data
                    parameters["kv_a_proj_with_mqa.weight"] = attn.module.kv_a_proj_with_mqa.weight.data
                    parameters["linear_gate.weight"] = attn.module.linear_gate.weight.data
        if build_attn_cache:
            self._shared_attn_gpu[tp_key] = cached_attn
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if (
            config.layout.phase == PHASE_DECODE
            and getattr(self, "_decode_eplb_plan", None) is not None
            and not use_resident_ep
        ):
            raise RuntimeError(
                "HyV4ParallelStrategyManager._materialize_phase: "
                "--decode-eplb-mode fixed requires resident EP decode"
            )
        if use_resident_ep:
            from batchgen.ops.moe.fused_moe_bf16_resident import (
                ResidentEPMoELayer,
                build_layer_shard,
            )

            expert_start = config.resident_experts.start
            num_local = len(config.resident_experts)
            weight_keys = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")

            def _get_host_expert(key):
                # Host weights live under expert_{i}_{j} in weights.host (aliased to routed_expert_{i}_{j}).
                if key in weights.host:
                    return weights.host[key]
                alt = key.replace("routed_expert_", "expert_", 1)
                return weights.host[alt]

            if self._decode_eplb_plan is not None and not self._decode_eplb_digest_verified:
                verify_fixed_eplb_plan_consistent(
                    self._decode_eplb_plan,
                    rank=self.global_rank,
                    device=device,
                )
                self._decode_eplb_digest_verified = True

            for i in range(config.first_k_dense_replace, len(model.model.layers)):
                moe = model.model.layers[i].mlp
                if fp8:
                    from .fp8_resident import ResidentFP8MoE

                    stack = self._fp8_resident_stacks.get(i)
                    if stack is None:
                        stack = ExpertStack.empty(num_local, rich.hidden_size,
                                                  rich.moe_intermediate_size, device)
                        for slot in range(num_local):
                            key = f"routed_expert_{i}_{expert_start + slot}"
                            stack.copy_expert(slot, _get_host_expert(key))
                        self._fp8_resident_stacks[i] = stack
                    moe._resident_ep_moe = ResidentFP8MoE(
                        stack, layer_idx=i, comm=config.comm, world_size=self.world_size,
                        rank=self.global_rank, expert_start=expert_start,
                        swiglu_limit=rich.swiglu_limit)
                else:
                    if i in self._resident_ep_shards:
                        w13, w2 = self._resident_ep_shards[i]
                    else:
                        w13_base, w2_base = build_layer_shard(
                            _get_host_expert,
                            i,
                            expert_start,
                            num_local,
                            rich.hidden_size,
                            rich.moe_intermediate_size,
                            device,
                            dtype=torch.bfloat16,
                            weight_keys=weight_keys,
                        )
                        if self._decode_eplb_plan is not None:
                            w13_full, w2_full = replicate_extra_expert_slots(
                                w13_base,
                                w2_base,
                                self._decode_eplb_plan,
                                i - config.first_k_dense_replace,
                                rank=self.global_rank,
                            )
                            del w13_base, w2_base
                            self._decode_eplb_shards[i] = (w13_full, w2_full)
                            w13, w2 = w13_full[:num_local], w2_full[:num_local]
                        else:
                            w13, w2 = w13_base, w2_base
                        self._resident_ep_shards[i] = (w13, w2)
                    moe._resident_ep_moe = ResidentEPMoELayer(
                        layer_idx=i,
                        w13=w13,
                        w2=w2,
                        comm=config.comm,
                        world_size=self.world_size,
                        rank=self.global_rank,
                        expert_start=expert_start,
                        swiglu_limit=float(rich.swiglu_limit),
                    )
                moe.attn_tp_size = tp_size
                moe.attn_tp_rank = tp_rank
                moe.attn_tp_group = tp_group
                moe._shared_tp_sharded = tp_size > 1
            self._resident_ep_built = True
            if self._decode_eplb_plan is not None and self._decode_eplb_tables is None:
                self._decode_eplb_tables = build_rank_eplb_tables(
                    self._decode_eplb_plan,
                    self.global_rank,
                    device,
                )
            if self._decode_eplb_plan is not None:
                validate_rank_eplb_tables(
                    self._decode_eplb_tables,
                    self._decode_eplb_shards,
                    first_k_dense_replace=config.first_k_dense_replace,
                    num_hidden_layers=len(model.model.layers),
                    num_logical_experts=rich.n_routed_experts,
                    device=device,
                    plan=self._decode_eplb_plan,
                    rank=self.global_rank,
                    context="HyV4ParallelStrategyManager",
                )
            bind_eager_eplb = (
                config.layout.phase == PHASE_DECODE
                and self._decode_eplb_plan is not None
            )
            for i in range(config.first_k_dense_replace, len(model.model.layers)):
                moe = model.model.layers[i].mlp
                if bind_eager_eplb:
                    moe_l = i - config.first_k_dense_replace
                    moe._eplb_shards = self._decode_eplb_shards[i]
                    moe._eplb_layer_tables = (
                        self._decode_eplb_tables[0][moe_l],
                        self._decode_eplb_tables[1][moe_l],
                        self._decode_eplb_tables[2][moe_l],
                    )
                else:
                    moe._eplb_shards = None
                    moe._eplb_layer_tables = None

            # Only materialize shared_expert_{i} in weights.resident_experts (TP-sharded);
            # routed experts live solely in the stacked _resident_ep_shards tensors.
            cached_shared = self._shared_expert_gpu.get(tp_key)
            if cached_shared is not None:
                weights.resident_experts = dict(cached_shared)
            else:
                shared_only = {}
                for key, module_weights in weights.resident_experts.items():
                    if not key.startswith("shared_expert_"):
                        continue
                    if tp_size > 1:
                        module_weights = {
                            name: shard_hy4_mlp_tensor(t, name, tp_size, tp_rank)
                            for name, t in module_weights.items()
                        }
                    shared_only[key] = _copy_weights(module_weights, device)
                self._shared_expert_gpu[tp_key] = shared_only
                weights.resident_experts = dict(shared_only)
        else:
            if fp8:
                # One layer-sized staging allocation shared by sequential layers.
                stream_stack = ExpertStack.empty(rich.n_routed_experts, rich.hidden_size,
                                                  rich.moe_intermediate_size, device)
                for layer in model.model.layers[rich.first_k_dense_replace:]:
                    layer.mlp._streamed_fp8_stack = stream_stack
            copied = {}
            for key, module_weights in weights.resident_experts.items():
                if tp_size > 1 and key.startswith("shared_expert_"):
                    module_weights = {
                        name: shard_hy4_mlp_tensor(t, name, tp_size, tp_rank)
                        for name, t in module_weights.items()
                    }
                copied[key] = _copy_weights(module_weights, device)
            weights.resident_experts = copied
            if tp_size > 1:
                for i in range(config.first_k_dense_replace, len(model.model.layers)):
                    moe = model.model.layers[i].mlp
                    moe.attn_tp_size = tp_size
                    moe.attn_tp_rank = tp_rank
                    moe.attn_tp_group = tp_group
                    moe._shared_tp_sharded = (not fp8 or f"shared_expert_{i}" in copied)

    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        if decode_buckets is not None:
            raise NotImplementedError(
                "HyV4ParallelStrategyManager.prewarm_decode_graphs: decode CUDA graph buckets "
                "are not implemented"
            )
        if self._decode_graph is None:
            return None
        if gpu_manager is not None:
            manager = getattr(gpu_manager, "primary", gpu_manager)
            phase_state.bind_decode_entry(
                AttnWrapperBase,
                gpu_paged_kv_manager=manager,
                gpu_paged_kv_manager_aux=getattr(gpu_manager, "auxiliary", None),
            )
        captured = self._decode_graph.prewarm_decode_graphs()
        if (
            (self.decode_graphs_persist_across_suspend or self.decode_prewarm_compiles_kernels)
            and not self._decode_graph.ladder_captured
        ):
            raise RuntimeError(
                f"HyV4 rank {self.global_rank}: decode graph prewarm captured no ladder "
                "for the configured resident decode instance"
            )
        return captured

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        # The worker supplies the global sequence list at entry and on each
        # step, before the local batch is rebound. IDs survive DP reassignment.
        if self.model is not None:
            self.model.mrope_deltas = {
                seq.global_idx: payload["mrope_position_delta"]
                for seq in batch_sequences
                if (payload := getattr(seq, "multimodal_inputs", None)) is not None
            }

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        return None


    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        return None

    def emit_prefill_profile_log(
        self, profile_topk, rank, local_rank, core_engine, weight_passes
    ) -> None:
        return None

    def on_decode_step_metadata(self, cache_seqlens, index_topk) -> None:
        return None

    def on_decode_step_empty(self) -> None:
        return None

    def on_decode_round_cleanup(self) -> None:
        return None

    def log_prefill_timing(self) -> None:
        return None

    def log_decode_timing(self) -> None:
        return None


read_supported_layouts(HyV4ParallelStrategyManager)
