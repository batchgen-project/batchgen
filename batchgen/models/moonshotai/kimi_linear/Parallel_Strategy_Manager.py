# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-Linear Parallel Strategy Manager (PSM).

BF16-only design (simpler than K2.5):
  - One model build serves both phases; wrappers route prefill/decode.
  - MoE prefill: pure DP — all 256 BF16 experts host-offloaded and streamed
    per rank by the copy engine (no collectives, no INT4/marlin).
  - MoE decode (decode_moe_mode="resident_ep", M4 P0.3): each rank holds its
    EP-8 shard resident (32 experts x 26 MoE layers, stacked BF16, ~11.8 GB)
    and runs all_gather -> fused_moe_bf16 -> comm.all_reduce(SUM) per layer
    (batchgen.ops.moe.fused_moe_bf16_resident seam). "streamed" falls back to
    the prefill-style streaming path.
  - Attention: NoPE-MLA layers use paged KV + FlashMLA decode; KDA layers
    use pooled conv/recurrent state (KimiLinearKDAWrapper pools).
  - Decode CUDA graphs (decode_graph_mode="graph"|"compare", M5.2 Phase A):
    per-layer attention spans plus the K3 resident-MXFP4 MoE segments are
    captured/replayed by KimiLinearDecodeGraph (cuda_graph_segments.py). The
    adapter's first prewarm captures its whole bucket ladder; a kept decode
    instance does that once per process, before readiness, and replays it
    across every phase switch (the resident EP shard lives in a fixed-address
    VmmArena that SUSPEND unmaps and activation refills in place);
    "eager" (default) installs the adapter but replays nothing, so
    batchgen_debug can switch modes on a live server; "off" installs nothing.

PSM <-> worker contract (methods, AttnWrapperBase class attrs the worker writes
each step, injected module attributes, comm handoff, weight-storage sharing,
KDA state pools) is documented in:
    batchgen-context/architecture/PSM_WORKER_CONTRACT.md
Read that first when modifying this file or batchgen_worker.py.
"""

import logging
import operator
import os
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from batchgen.ops.attention.mla.context_parallel import KVOwnership
from batchgen.ops.attention.mla.kv_shard import kv_shard_for
from batchgen.models.wrappers import AttnWrapperBase, phase_state
from batchgen.contracts.parallel_declaration import (
    GROUP_ATTENTION,
    GROUP_DIVISOR,
    GROUP_WORLD,
    KV_CONTEXT_PARALLEL,
    KV_REPLICATED,
    PHASE_DECODE,
    PHASE_PREFILL,
    RESIDENCY_RESIDENT,
    RESIDENCY_STREAMED,
    SCHEME_DP,
    SCHEME_EP,
    SCHEME_TP,
    LayoutSupport,
    ModuleSupport,
)
from batchgen.contracts.phase_lifecycle import (
    AdmitContext,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
)

from .block_residual import (
    BlockResidualCarrier,
    decoder_layer_forward_block_residual,
    make_output_block_residual_pre_hook,
)
from .config import is_k3_model_type, require_num_routed_experts
from .planner import dcp_replicate_q_proj
from .serving_modules import (
    dense_decode_serving,
    dsa_materialize_pool_segment_index_keys,
    fuse_dsa_decode_projections,
    fuse_kda_decode_projections,
    kda_decode_serving,
    kda_prefill_serving,
    mla_decoding_nope_with_pagekv,
    mla_materialize_pool_segment,
    mla_prefill_nope,
    mla_prefill_nope_prepacked,
    moe_forward_serving,
    prepare_flashinfer_kda_conv_weight,
    supports_flashinfer_kda_decode,
)
from .tp_weight_sharding import (
    shard_mla_tensor,
    shard_shared_expert_tensor,
)
from .wrappers import (
    KimiLinearAttnWrapper,
    KimiLinearExpertWrapper,
    KimiLinearKDAWrapper,
)


def _replace_param(root_module, dotted_name, tensor):
    """Replace a leaf nn.Parameter by object (materializes meta params).

    `param.data = tensor` (set_data) cannot convert a meta parameter to a
    concrete tensor, so we swap the Parameter object instead.
    """
    *parent, leaf = dotted_name.split(".")
    mod = root_module.get_submodule(".".join(parent)) if parent else root_module
    mod._parameters[leaf] = torch.nn.Parameter(tensor.detach(), requires_grad=False)


# Slots in the KDA state pool reserved for decode-graph scratch rather than
# user sequences. The planner allocates the pool as ``sequence_slots + 1``
# (planner.py kda_state_slots); this is that "+ 1".
_KDA_GRAPH_SCRATCH_SLOTS = 1

# Every prefill MoE mode set_prefill_moe_mode accepts.
PREFILL_MOE_MODES = ("streamed", "resident_ep", "streamed_sp8", "streamed_tp")

# Reserved synthetic sequence ids for the startup decode probe's KDA slots.
# The id only has to be distinct from everything that can hold a slot in the
# same KDAStateGPUManager: admitted sequences are non-negative, the decode
# graph's scratch slot is GRAPH_SCRATCH_SEQ_ID = -1_000_001
# (cuda_graph_segments.py), and prefix-pool segment pseudo sids are
# ``-(rank + 1 + world_size * counter)`` (batchgen_worker.py
# ``_next_pool_segment_sid``) — small negatives that grow by one per segment.
# Probing from -3_000_000_001 downward is outside all of these for any
# realistic campaign, and ``startup_decode_probe_step`` still refuses if an
# id is somehow already mapped.
_KDA_PROBE_SEQ_ID_BASE = -3_000_000_001

# Per-token fp32 scale bytes of DeepGEMM's page-split FP8 index-key carrier.
# The authoritative constant is
# ``batchgen_kernels.attention.dsa.indexer_k_quant.SCALE_BYTES_PER_TOKEN``;
# it is not imported here because that package's ``__init__`` needs triton
# (absent on CPU test environments), and the layout itself is a fixed kernel
# ABI the real writer validates (``cache_is_page_split``) before any launch.
_DSA_PAGE_SPLIT_SCALE_BYTES = 4


class StartupDecodeProbeError(RuntimeError):
    """The startup decode probe cannot honor its cap-width contract."""


@dataclass(frozen=True)
class StartupDecodeProbePlan:
    """The bounded synthetic decode shape used by the startup probe."""

    batch_size: int
    past_tokens: int = 1


def plan_startup_decode_probe(
    padding_bsz: int, configured_cap: int
) -> StartupDecodeProbePlan:
    """Validate and describe one cap-width synthetic decode step.

    Local copy of the gpt-oss probe seam
    (batchgen/models/openai/gpt_oss_120b/Parallel_Strategy_Manager.py):
    model families do not import one another's modules, so the helper is
    duplicated here rather than cross-imported.
    """
    try:
        if isinstance(padding_bsz, bool) or isinstance(configured_cap, bool):
            raise TypeError("bool is not a batch-width integer")
        requested = operator.index(padding_bsz)
        cap = operator.index(configured_cap)
    except (TypeError, ValueError) as exc:
        raise StartupDecodeProbeError(
            "startup decode probe requires integer padding_bsz and configured cap"
        ) from exc
    if requested <= 0:
        raise StartupDecodeProbeError(
            f"startup decode probe requires padding_bsz > 0, got {requested}"
        )
    if cap <= 0:
        raise StartupDecodeProbeError(
            f"startup decode probe has no configured positive cap (got {cap})"
        )
    if requested > cap:
        raise StartupDecodeProbeError(
            "startup decode probe width exceeds configured decode cap: "
            f"padding_bsz={requested}, configured_cap={cap}"
        )
    return StartupDecodeProbePlan(batch_size=requested)


def uniform_expert_assignment(
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    device=None,
) -> torch.Tensor:
    """Return a row-major, round-robin top-k assignment over all experts.

    Local copy of the gpt-oss helper (same rationale as
    ``plan_startup_decode_probe``).
    """
    try:
        if any(isinstance(value, bool) for value in (num_rows, num_experts, top_k)):
            raise TypeError("bool is not an assignment dimension")
        rows = operator.index(num_rows)
        experts = operator.index(num_experts)
        k = operator.index(top_k)
    except (TypeError, ValueError) as exc:
        raise StartupDecodeProbeError(
            "uniform expert assignment requires integer dimensions"
        ) from exc
    if rows < 0 or experts <= 0 or k <= 0 or k > experts:
        raise StartupDecodeProbeError(
            "invalid uniform expert assignment shape: "
            f"rows={rows}, experts={experts}, top_k={k}"
        )
    row_starts = (torch.arange(rows, device=device, dtype=torch.long) * k) % experts
    offsets = torch.arange(k, device=device, dtype=torch.long)
    return (row_starts[:, None] + offsets[None, :]) % experts


class KimiLinearParallelStrategyManager:
    """Parallel Strategy Manager for Kimi-Linear (KDA + NoPE-MLA hybrid)."""

    rank_token_counts_on_cpu = True

    # The layouts this family implements (batchgen.contracts.parallel_declaration); a
    # resolved layout outside this table is refused at start-up by name. Attention
    # is replicated at group size 1 and head-parallel over the attention group
    # otherwise; the MoE follows the planner-resolved mode (``streamed``,
    # ``streamed_sp8`` on the TP8 group, ``resident_ep`` over the world).
    _dp8_prefill = False
    _dp8_arena = None
    _dp8_bundle = None
    _dp8_prefill_kda_state = None
    _dp8_active: bool = False
    _decode_bindings = None
    _decode_kda_manager = None

    SUPPORTED_LAYOUTS = {
        PHASE_PREFILL: (
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
                ModuleSupport(SCHEME_EP, (RESIDENCY_STREAMED,), 8),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT, RESIDENCY_STREAMED)),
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
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR),
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), 8),
                ModuleSupport(SCHEME_EP, (RESIDENCY_STREAMED,), GROUP_ATTENTION),
            ),
            # Tensor-parallel streamed prefill MoE (--prefill-moe-tp 8): every
            # rank of the TP8 attention group streams every expert at a 1/8
            # intermediate slice (copy plan), native FP4 only.
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), 8),
                ModuleSupport(SCHEME_TP, (RESIDENCY_STREAMED,), GROUP_ATTENTION),
            ),
        ),
        PHASE_DECODE: (
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
            # Head-parallel decode attention, its KV replicated over the
            # group or sharded by decode context parallel
            # (--decode-attention-cp: each KV page on one rank of the group,
            # partials merged by log-sum-exp; Blackwell only, refused with the
            # prefix cache).
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR,
                              kv_shards=(KV_REPLICATED, KV_CONTEXT_PARALLEL)),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
            # Tensor-parallel decode MoE (--decode-moe-tp <world>): every rank
            # holds every routed expert at a 1/world intermediate slice, native
            # FP4 only (planner.check_decode_moe_layout_runnable). Declared with
            # head-parallel attention only; DP attention with it stays refused.
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR,
                              kv_shards=(KV_REPLICATED, KV_CONTEXT_PARALLEL)),
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
                ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)),
            ),
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR),
                ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)),
            ),
        ),
    }

    def __init__(
        self,
        loaded_model_config,
        engine_config,
        model_config,
        core_engine,
        skeleton_state_dict,
        rank,
        global_rank,
        world_size,
    ):
        self.loaded_model_config = loaded_model_config
        self.engine_config = engine_config
        self.model_config = model_config
        self.core_engine = core_engine
        self.skeleton_state_dict = skeleton_state_dict
        self.rank = rank
        self.global_rank = global_rank
        self.world_size = world_size

        self.model = None
        self.weight_copy_task = {}
        self.state_dict_name_map = {}

        # K3 (and K3.1) vs 48B: the same family test the rest of the family
        # reads (config.is_k3_model_type — kimi_initializer.is_k3,
        # kimi_parameter_server). Skeleton key translation, the resident/
        # streamed prefill modes, distributed weights and the TP-G seams all
        # branch on it.
        self._is_k3 = is_k3_model_type(getattr(loaded_model_config, "model_type", None))
        self._distributed_weight_sharded = bool(
            getattr(
                engine_config.Basic_Config,
                "distributed_weight_sharded",
                False,
            )
        )
        if self._distributed_weight_sharded and (
            not self._is_k3 or world_size not in (16, 32)
        ):
            raise ValueError(
                "distributed host weights require K3 with world_size=16 "
                "(2 nodes) or world_size=32 (4 nodes)"
            )
        # Weight transport (initializer-set from the distributed store config,
        # no env var). "host_rdma" is the validated default in which every rank
        # pulls its own 112-expert shard; "hierarchical_gdr" pulls on eight
        # source ranks and replicates GPU-to-GPU across nodes.
        self._distributed_weight_transport = str(
            getattr(
                engine_config.Basic_Config,
                "distributed_weight_transport",
                "host_rdma",
            )
        )
        if self._distributed_weight_transport not in (
            "host_rdma",
            "hierarchical_gdr",
        ):
            raise ValueError(
                "distributed_weight_transport must be 'host_rdma' or "
                f"'hierarchical_gdr', got "
                f"{self._distributed_weight_transport!r}"
            )
        self._hierarchical_gdr = (
            self._distributed_weight_transport == "hierarchical_gdr"
        )
        # S4: hierarchical_gdr IS the replica seam - the copy engine owns
        # the cross-node payload transport on every member and the layer
        # runs the uniform single-node ingress. There is no model-layer
        # broadcast path any more.
        self._cross_seam = self._hierarchical_gdr

        # `model_config` is a ModelConfig, which has NO `n_routed_experts`
        # field at all — the old `getattr(..., 256) or 256` here therefore
        # evaluated to 256 unconditionally, for every model. Harmless on the
        # 48B (which really has 256) and a silent 3.5x undercount on K3's 896.
        self.num_experts = require_num_routed_experts(loaded_model_config)
        assert self.num_experts % world_size == 0, (
            f"num_experts {self.num_experts} not divisible by world_size {world_size}"
        )
        self.experts_per_rank = self.num_experts // world_size
        self.local_expert_start = self.global_rank * self.experts_per_rank

        self._kda_pool_slots = int(getattr(
            engine_config.GPU_Buffer_Config, "kda_state_slots", 256
        ))
        # Slots the planner added for pooled prefix segments (planner.py
        # _K3_PREFIX_SEGMENT_STATE_SLOTS); never user capacity.
        self._kda_segment_slots = int(getattr(
            engine_config.GPU_Buffer_Config, "kda_prefix_segment_slots", 0
        ))
        # M-PR-6: stream attn / kda_attn / shared_expert too (planner-set,
        # default False so the validated 48B path stays fully resident).
        self._stream_all_modules = bool(getattr(
            engine_config.Basic_Config, "stream_all_modules", False
        ))

        # M2a: head-parallel TP for KDA. G=1 is the validated single-shard
        # path (every derived value collapses to "all heads on this rank", so
        # every KDA seam below is byte-identical to before). G>1 slices
        # kda_num_heads across G contiguous ranks (one attn_tp sub-group per
        # block of G ranks); this rank owns heads [rank%G * Hl : +Hl].
        # The group size comes from the layout the planner resolved before
        # this manager was built. Permanent modules use decode geometry.
        layout = engine_config.Basic_Config.server_layout
        G = int(layout.decode.attention.group_size)
        self._decode_attn_tp_size = G
        self._prefill_attn_tp_size = int(layout.prefill.attention.group_size)
        self._dp8_prefill = self._prefill_attn_tp_size != G
        if self._dp8_prefill and not (
            self._is_k3 and loaded_model_config.model_type == "kimi_k31"
            and loaded_model_config.num_dsa_layers
            and self._prefill_attn_tp_size == 1 and world_size == G == 8
            and layout.prefill.attention.residency == RESIDENCY_RESIDENT
            and layout.prefill.moe.scheme == SCHEME_EP
            and layout.prefill.moe.group_size == 8
            and layout.prefill.moe.residency == RESIDENCY_STREAMED
        ):
            raise ValueError(
                "Unsupported Kimi-Linear phase layout: "
                f"planned layout has prefill {layout.prefill.attention.render()} "
                f"and decode {layout.decode.attention.render()}"
            )
        kda_num_heads = int(loaded_model_config.kda_num_heads)
        assert kda_num_heads % G == 0, (
            f"kda_num_heads {kda_num_heads} not divisible by "
            f"attention_group_size {G}"
        )
        assert world_size % G == 0, (
            f"world_size {world_size} not divisible by "
            f"attention_group_size {G}"
        )
        self._attn_tp_size = G
        self._decode_custom_allreduce = getattr(
            engine_config.Basic_Config, "decode_custom_allreduce", False
        )
        self._decode_comm_backend = getattr(
            engine_config.Basic_Config, "decode_comm_backend", None
        ) or ("custom_ar" if self._decode_custom_allreduce else "nccl")
        self._decode_tp_comm = None
        if self._decode_comm_backend in ("custom_ar", "mixed_comm") and (
            not self._is_k3 or world_size != 8 or G != 8
        ):
            flag = (
                "--decode-comm-backend=mixed_comm"
                if self._decode_comm_backend == "mixed_comm"
                else "--decode-custom-allreduce"
            )
            raise RuntimeError(
                f"{flag} requires a Kimi-K3 family model "
                f"with single-node TP8, got world size {world_size} and decode attention TP{G}"
            )
        # Decode context parallel: the planned decode attention slot shards its
        # KV over this group. One fact, read here from the planned layout, that
        # both builds the attention modules' KV objects (_decode_kv_ownership)
        # and reports the built layout (parallel_declaration).
        self._decode_context_parallel = (
            layout.decode.attention.kv_shard == KV_CONTEXT_PARALLEL
        )
        self._dcp_replicate_q_proj = dcp_replicate_q_proj(
            getattr(loaded_model_config, "model_type", None), layout.decode.attention
        )
        self._attn_tp_rank = global_rank % G
        self._attn_tp_group_id = global_rank // G
        self._attn_tp_hl = kda_num_heads // G
        self._attn_tp_head_dim = int(loaded_model_config.kda_head_dim)
        self._attn_tp_group = None  # torch NCCL sub-group, built at configure
        # The group the streamed prefill experts are partitioned over is the
        # layout's prefill MoE group, a quantity of its own: it decides which
        # experts this rank streams and which ranks assemble a layer's weights.
        # Size 1 means no streamed expert group (every rank streams all
        # experts, or the experts are resident).
        prefill_moe = layout.prefill.moe
        expert_group = (
            int(prefill_moe.group_size)
            if prefill_moe.residency == RESIDENCY_STREAMED
            and prefill_moe.scheme in (SCHEME_EP, SCHEME_TP)
            else 1
        )
        assert world_size % expert_group == 0, (
            f"world_size {world_size} not divisible by the streamed expert "
            f"group size {expert_group}"
        )
        self._streamed_expert_group_size = expert_group
        self._streamed_expert_group_rank = global_rank % expert_group
        self._streamed_expert_group_id = global_rank // expert_group
        # World-level, so built once per process and reused by every later
        # model rebuild (``_build_attn_tp_group``). The signature is the
        # (world_size, attention TP degree) the live groups were built for; a
        # later build request that disagrees is refused by name there.
        self._attn_tp_groups_built = False
        self._attn_tp_group_signature = None
        # Weight assembly has its own communicator, over the streamed expert
        # group (built only when the layout has one).  The streamed-SP8
        # prefetcher launches the next layer's six all-gathers from a host
        # thread while the main thread runs the next layer's attention.  A
        # separate process group prevents those collectives from being
        # ordered against attention's all-reduces when ranks reach the
        # prefetch point at slightly different times.
        self._weight_tp_group = None
        # Hierarchical GDR adds a third communicator family: eight cross-node
        # groups, one per local TP slot, each carrying that slot's 112-expert
        # shard from its single source rank to the remaining nodes.
        self._cross_weight_group = None
        self._cross_weight_root = None
        self._cross_weight_source = False
        if self._hierarchical_gdr and not (
            self._distributed_weight_sharded
            and world_size in (16, 32)
            and self._attn_tp_size == 8
        ):
            raise ValueError(
                "hierarchical_gdr weight transport is defined only for the "
                "distributed K3 TP8/world16 or TP8/world32 topology; got "
                f"distributed_weight_sharded={self._distributed_weight_sharded}, "
                f"world_size={world_size}, "
                f"attention_group_size={self._attn_tp_size}"
            )
        if self._hierarchical_gdr:
            self._require_hierarchical_gdr_runtime()
        if self._stream_all_modules and self._attn_tp_size > 1:
            # Streamed KDA feeds full-96-head tensors from the copy-engine
            # ring, which _load_kda_modules never sees, so the head slice
            # below cannot run — the DP x TP token-flow + streamed-shard seam
            # is M2b (core), out of M2a scope. Fail by name here rather than
            # crash on a shape mismatch 93 layers into decode.
            raise NotImplementedError(
                "attention_group_size>1 with stream_all_modules is not wired "
                "(M2a shards the RESIDENT KDA load path; streamed-KDA head "
                "sharding is M2b). Run head-parallel KDA with "
                "stream_all_modules off."
            )
        self._comm = None
        # True while the resident EP shard is mapped, filled and attached to
        # the live model (what a decode forward or graph replay may read).
        self._resident_ep_built = False
        # The MoE blocks this manager attached a resident layer to. The shard
        # is manager-owned, so its release walks this record, never
        # ``self.model``: the worker's end-of-interval deep free drops the
        # model reference while the captured decode graph still keeps the
        # model, and the shard on it, alive.
        self._resident_ep_moes = []
        # Process-lifetime home of the resident EP shard: one fixed-address
        # VmmArena per rank, created and carved into per-(layer, local expert,
        # projection) rows by the first build, plus the per-layer shard record
        # (rows, pointer tables, bound kernels) over it. Decode SUSPEND unmaps
        # the arena, so its HBM serves the streamed prefill; every later build
        # maps it again and refills the same rows from the host store, so the
        # pointer tables and every decode graph that baked them stay valid.
        self._resident_ep_arena = None
        self._resident_ep_shards = {}
        # Different resident EP and TP partitions need different fixed views.
        # Only the active partition owns physical pages.
        self._resident_mode = None
        self._parked_resident = {}
        self._streamed_sp8_buffer = None
        # Whether the build TP-shards the LatentMoE projections. Fixed by the
        # planner and the topology, so the server prefill mode below is known
        # before any model exists.
        self._latent_tp_planned = self._plans_latent_tp_sharding()
        self._prefill_moe_mode = self.default_prefill_moe_mode()
        self._decode_graph = None
        # Worker phase-instance reuse protocol (default lifecycle). The worker
        # sets ``reuse_phase_instances``; ``_instances_are_reused`` decides
        # whether this manager honours it and publishes the instance tuples.
        self.reuse_phase_instances = False
        self.prefill_instance = None
        self.decode_instance = None
        # "prefill" / "decode" once a phase has been entered on the model.
        self._active_phase = None

    # ------------------------------------------------------------------ #
    #  Phase-instance reuse protocol                                     #
    # ------------------------------------------------------------------ #

    @property
    def persistent_phase_instances(self):
        """Always False: ``--persistent-phase-instances`` is not supported.

        The worker's flag gate admits any manager with ``activate_decoding``
        and then writes True here, so the refusal has to live in the setter
        to stay at startup instead of surfacing at the first phase switch.
        """
        return False

    @persistent_phase_instances.setter
    def persistent_phase_instances(self, value):
        if value:
            raise RuntimeError(
                "Kimi-K3 does not support --persistent-phase-instances; it "
                "uses the default phase-instance reuse lifecycle"
            )

    @property
    def _instances_are_reused(self):
        """Whether the worker's reuse request is honoured for this deployment.

        Honoured only with a resident decode MoE (EP or TP). Streamed decode
        keeps a non-empty routed-expert decode task, which the reuse
        activation refuses.
        """
        if not self.reuse_phase_instances:
            return False
        return self._decode_moe_is_resident()

    @property
    def decode_experts_resident(self):
        """Whether the decode instance's routed experts are resident AND active.

        The worker treats a resident decode instance as the active one
        and skips the prefill->decode switch while the instance is active.
        A resident-EP prefill also builds the shard, so the shard alone would
        keep the model in prefill mode through decode.
        """
        return bool(self._resident_ep_built and self._active_phase == "decode")

    @property
    def decode_graphs_persist_across_suspend(self):
        """Whether the kept decode instance owns decode graphs that outlive SUSPEND.

        True when this deployment keeps its decode instance across phase
        switches (``_instances_are_reused``) and the planner selected a
        captured decode graph mode. The graphs are this manager's
        (``KimiLinearDecodeGraph``), captured once per process by the
        worker's startup decode graph capture through
        ``prewarm_decode_graphs`` before readiness, and replayed by every
        later decode activation: SUSPEND keeps them, the resident EP shard
        they bake lives at fixed addresses (``_resident_ep_arena``), and the
        KV pool is remapped at its reserved addresses by the worker.
        """
        graph = getattr(self, "_decode_graph", None)
        # The mode in force, not only the planner's: under the server debug
        # state ``kimi_decode_graph_mode: eager`` nothing is captured, so the
        # kept instance owns no graphs and the startup capture expects none.
        mode = self._decode_graph_mode() if graph is None else graph.capture_mode()
        return bool(self._instances_are_reused and mode in ("graph", "compare"))

    def release_decode_routed_experts(self):
        """SUSPEND leaves identical resident MoE weights mapped (C1, C6).

        Both resident slots span the world. The manager owns one rank, one
        host store and one weight backend for its lifetime, so equal slots
        imply identical expert ownership, TP slices and byte layout. KV and
        attention state are handled independently by the worker.
        """
        layout = self.engine_config.Basic_Config.server_layout
        if (self.prefill_uses_resident_ep() and self._decode_moe_is_resident()
                and layout.prefill.moe == layout.decode.moe):
            logging.info(
                "[K3_MOE] kept isomorphic resident arena %s (0 B moved)",
                layout.decode.moe.render(),
            )
            return
        self._release_resident_ep_decode()

    def _publish_prefill_instance(self):
        if self._instances_are_reused:
            self.prefill_instance = (self.model, self.weight_copy_task)
        return self.model, self.weight_copy_task

    def _publish_decode_instance(self):
        if self._instances_are_reused:
            self.decode_instance = (self.model, self.weight_copy_task)
        return self.model, self.weight_copy_task

    def _require_built_model(self, phase):
        if self.model is None:
            raise RuntimeError(
                f"Kimi-K3 activate_{phase} found no model: phase activation "
                "never builds one, so the instance was dropped (for example "
                "by deep_free_model_memory) while the worker still treated "
                "it as reusable"
            )

    def activate_prefill(self):
        """Switch the built model into the selected prefill mode."""
        self._require_built_model("prefill")
        start = time.perf_counter()
        stages = self._enter_prefill()
        self._log_phase_activation("prefill", start, stages)
        return self._publish_prefill_instance()

    def activate_decoding(self):
        """Switch the kept model into decode: map and refill the resident
        shard in place; the decode graphs captured at startup are replayed.

        No ladder assertion here. The startup sequence activates decode
        before the worker's capture seam runs, and may do so more than once
        (``worker_lifecycle_engine.prepare_deployment``: load the decode
        model, size the pool, THEN capture), so an activation cannot tell
        "the ladder is not captured yet" from "a SUSPEND lost it". The
        invariant lives where the capture happens instead:
        ``prewarm_decode_graphs`` refuses to return without a ladder for a
        kept instance, and a KV-signature change after capture fails loud.
        """
        self._require_built_model("decoding")
        start = time.perf_counter()
        stages = self._enter_decoding()
        self._log_phase_activation("decoding", start, stages)
        return self._publish_decode_instance()

    def _log_phase_activation(self, phase, start, stages):
        # Every rank: a slow node is only visible in its own ranks' timings.
        total = time.perf_counter() - start
        memory = ""
        if torch.cuda.is_available():
            free, device_total = torch.cuda.mem_get_info(
                self.engine_config.Basic_Config.device_torch
            )
            memory = " free=%.2fGiB total=%.2fGiB" % (
                free / (1024 ** 3), device_total / (1024 ** 3)
            )
        logging.info(
            "[K3_PHASE] rank %s activate_%s total=%.3fs %s prefill_moe_mode=%s "
            "resident_ep_built=%s%s",
            self.global_rank,
            phase,
            total,
            " ".join(
                "%s=%.3fs" % (name, seconds)
                for name, seconds in stages.items()
            ),
            self._prefill_moe_mode,
            self._resident_ep_built,
            memory,
        )

    # ------------------------------------------------------------------ #
    #  Phase configuration                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _require_hierarchical_gdr_runtime():
        """Fail closed unless implicit NCCL launch ordering is supported."""
        if os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1":
            raise RuntimeError(
                "hierarchical_gdr requires NCCL_LAUNCH_ORDER_IMPLICIT=1 "
                "before process-group initialization so cross-node weight "
                "broadcasts can overlap TP8 collectives without a "
                "cross-communicator launch-order deadlock"
            )

        nccl_version = torch.cuda.nccl.version()
        if not isinstance(nccl_version, tuple) or len(nccl_version) < 2:
            raise RuntimeError(
                "hierarchical_gdr could not verify the NCCL runtime version; "
                f"torch.cuda.nccl.version() returned {nccl_version!r}"
            )
        nccl_major_minor = tuple(int(value) for value in nccl_version[:2])
        if nccl_major_minor < (2, 26):
            raise RuntimeError(
                "hierarchical_gdr requires NCCL >=2.26 for implicit launch "
                f"ordering, got {nccl_version!r}"
            )

        cuda_version = torch.version.cuda
        try:
            cuda_major_minor = tuple(
                int(value) for value in cuda_version.split(".")[:2]
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "hierarchical_gdr could not verify torch.version.cuda; "
                f"got {cuda_version!r}"
            ) from exc
        if len(cuda_major_minor) < 2 or cuda_major_minor < (12, 3):
            raise RuntimeError(
                "hierarchical_gdr requires CUDA >=12.3 for implicit launch "
                f"ordering, got {cuda_version!r}"
            )

    def set_comm(self, comm):
        """Receive the BatchGen NCCL communicator from the worker. Consumed by
        the resident-EP decode MoE (all_gather + all_reduce per MoE layer);
        the streamed prefill path uses no collectives."""
        self._comm = comm

    def set_prefill_moe_mode(self, mode):
        """Install the server prefill MoE mode on the built model's manager.

        The worker calls it once, at startup, with the mode
        ``default_prefill_moe_mode`` returned; every prefill wave of the
        server runs that mode. ``streamed`` is the legacy replicated pure-DP
        path. ``streamed_sp8`` exchanges routed latents within the node.
        TP8 splits replicated token rows while DP8 already owns its rows.
        """
        if getattr(self, "_dp8_prefill", False) and mode != "streamed_sp8":
            raise ValueError("DP8 prefill requires streamed_sp8 (ep8:streamed)")
        self._prefill_moe_mode = self._validated_prefill_moe_mode(
            mode, resident_shard_built=self._resident_ep_built
        )

    def _validated_prefill_moe_mode(self, mode, *, resident_shard_built):
        """Normalize ``mode`` and refuse one this topology cannot run. The rule
        lives with the planner (``planner.validated_prefill_moe_mode``)."""
        from batchgen.models.moonshotai.kimi_linear.planner import (
            validated_prefill_moe_mode,
        )

        return validated_prefill_moe_mode(
            mode,
            is_k3=self._is_k3,
            latent_tp_planned=self._latent_tp_planned,
            distributed_weight_sharded=getattr(
                self, "_distributed_weight_sharded", False
            ),
            resident_shard_built=resident_shard_built,
        )

    def default_prefill_moe_mode(self):
        """Return the server prefill MoE mode, fixed for the server's lifetime.

        The worker reads it once and every prefill wave runs it; no batch
        changes it. It is the path of the planned layout's prefill MoE slot
        (``planner.prefill_moe_path``): the planner resolved that layout from
        the launch parameters and the weight topology before this manager
        was built, and refused a request the topology cannot run there. The
        resident EP shard a distributed ``resident_ep`` server needs is built
        by the startup decode configure before the worker installs the mode,
        and ``set_prefill_moe_mode`` re-checks it then.
        """
        from batchgen.models.moonshotai.kimi_linear.planner import (
            prefill_moe_path,
        )

        return prefill_moe_path(
            self.engine_config.Basic_Config.server_layout.prefill.moe
        )

    def prefill_uses_resident_ep(self):
        # Worker protocol name: both resident schemes use world collectives
        # and the resident token cap. The layout alone selects shard ownership.
        return self._prefill_moe_mode == "resident_ep"

    def _prefill_layout_mode(self):
        if self.prefill_uses_resident_ep():
            slot = self.engine_config.Basic_Config.server_layout.prefill.moe
            return f"resident_{slot.scheme}"
        return self._prefill_moe_mode

    def release_decode_graph(self):
        """Drop captured decode graphs; they bake GPU KV-pool addresses.

        Only at decode RETIRE and at a model rebuild: a kept decode instance
        replays its graphs across every SUSPEND.
        """
        if self._decode_graph is not None:
            self._decode_graph.release()
            self._decode_graph = None

    def prefill_uses_streamed_sp8(self):
        """Whether prefill streams the routed experts over the attention group
        (token rows split over the group, one grouped MoE per layer, gather and
        reduce_scatter inside it). True for both schemes of that group:
        ``streamed_sp8`` (each rank streams whole experts of its 1/group
        partition) and ``streamed_tp`` (each rank streams every expert at a
        1/group intermediate slice); ``_prefill_moe_scheme`` tells them apart."""
        return self._prefill_moe_mode in ("streamed_sp8", "streamed_tp")

    def _prefill_moe_scheme(self):
        """"tp" for the tensor-parallel streamed prefill MoE, else "ep"."""
        return "tp" if self._prefill_moe_mode == "streamed_tp" else "ep"

    def gather_prefill_hidden_rows(self, hidden_states, num_global_rows):
        """Gather intermediate residual shards without final-weight waits or host reads."""
        from .moe_tp_reshard import balanced_row_split

        start, end = balanced_row_split(num_global_rows, self._attn_tp_size)[self._attn_tp_rank]
        if hidden_states.shape[:2] != (1, end - start):
            raise ValueError("streamed SP8 layer tap has the wrong shard shape")
        output = hidden_states.new_zeros((num_global_rows, hidden_states.shape[-1]))
        output[start:end].copy_(hidden_states[0])
        torch.distributed.all_reduce(output, group=self._attn_tp_group)
        return output

    def gather_prefill_last_token_hidden(
        self, hidden_states, last_token_indices, num_global_rows, trace=None
    ):
        """Reassemble only sequence-final rows from the TP8 token shards.

        Streamed-SP8 carries one contiguous token-row shard through the final
        depth mix and norm.  The worker still needs one final hidden vector per
        replicated sequence for its unchanged sampling/writeback contract, but
        gathering every token row here would discard the whole-stack sharding
        win.  Exactly one TP rank owns each requested global row, so a small
        zero-filled all-reduce reconstructs the requested vectors exactly.

        ``trace`` is the batch-level ``prefix_pool_epilogue_trace`` recorder or
        None. It is given the shard, the owned mask and the per-row norms on
        both sides of the all-reduce, because none of that is visible to the
        caller; production behaviour with ``trace=None`` is unchanged. Every
        trace statement here is wrapped: this function runs a collective, so a
        diagnostics failure before the all_reduce would strand every other
        rank inside it.
        """

        from batchgen.prefix_reuse.probe_guard import run_probe

        if getattr(self, "_dp8_prefill", False) or not self.prefill_uses_streamed_sp8():
            selected = hidden_states[0, last_token_indices, :]
            if trace is not None:
                from batchgen.prefix_reuse.epilogue_trace import (
                    record_unsharded_gather,
                )

                run_probe(
                    "epilogue_trace.gather_unsharded",
                    lambda: record_unsharded_gather(
                        trace,
                        selected,
                        num_global_rows=int(hidden_states.shape[1]),
                        manager=self,
                    ),
                    rank=self.global_rank,
                )
            return selected

        from .moe_tp_reshard import balanced_row_split

        num_global_rows = int(num_global_rows)
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError(
                "streamed-SP8 final hidden state must have shape (1, rows, hidden)"
            )
        if hidden_states.shape[1] == num_global_rows:
            return hidden_states[0, last_token_indices, :]

        start, end = balanced_row_split(
            num_global_rows, self._attn_tp_size
        )[self._attn_tp_rank]
        if hidden_states.shape[1] != end - start:
            raise ValueError(
                "streamed-SP8 final hidden state has the wrong local row count"
            )

        # Keep the result shape fixed on every rank. Boolean indexing would
        # first have to read the number of locally owned rows back from CUDA.
        owned = (last_token_indices >= start) & (last_token_indices < end)
        if end > start:
            local = (last_token_indices - start).clamp(0, end - start - 1)
            selected = hidden_states[0].index_select(0, local)
            selected.masked_fill_(~owned[:, None], 0)
        else:
            selected = hidden_states.new_zeros(
                (last_token_indices.numel(), hidden_states.shape[-1])
            )
        # Canary for the gather bug: every last-token row this rank owns must
        # carry a real hidden state, so an all-zero owned row means the gather
        # dropped it. The serving path must not read a device scalar here.
        owned_all_zero = owned & (selected.abs().sum(dim=-1) == 0)
        if selected.is_cuda:
            torch._assert_async(~owned_all_zero.any(), "K3 prefill gathered an all-zero owned row")
        elif owned_all_zero.any():
            logging.warning(
                "[K3_PREFILL_GATHER] rank %s: %d of %d owned last-token rows "
                "are all-zero (shard=[%d, %d), global_rows=%d)",
                self.global_rank, int(owned_all_zero.sum()), int(owned.sum()),
                start, end, num_global_rows,
            )

        output_norm = getattr(
            self.model.model, "output_attn_res_norm", None
        )
        order_wait = getattr(
            output_norm, "_streamed_sp8_order_wait", None
        )
        if order_wait is not None:
            order_wait()

        import torch.distributed as dist

        # Read BEFORE the collective, so it must not be able to skip it.
        pre_norms = (
            run_probe(
                "epilogue_trace.gather_pre_norms",
                lambda: selected.detach().float().norm(dim=-1).tolist(),
                rank=self.global_rank,
            )
            if trace is not None else None
        )
        dist.all_reduce(selected, group=self._attn_tp_group)
        if trace is not None:
            run_probe(
                "epilogue_trace.gather_record",
                lambda: trace.record_gather(
                    attn_tp_rank=self._attn_tp_rank,
                    attn_tp_size=self._attn_tp_size,
                    num_global_rows=num_global_rows,
                    shard_start=start, shard_end=end,
                    owned=owned.detach().cpu().tolist(),
                    pre_norms=pre_norms,
                    post_norms=selected.detach().float().norm(dim=-1).tolist(),
                    canary_zero_rows=int(owned_all_zero.sum()),
                ),
                rank=self.global_rank,
            )
        return selected

    def streamed_sp8_requires_global_pass_alignment(self):
        """Whether every node must join each streamed prefill model pass."""
        return bool(getattr(self, "_dp8_prefill", False)) or (
            self.prefill_uses_streamed_sp8() and self._hierarchical_gdr
        )

    def run_streamed_sp8_transport_only_prefill(self, num_passes):
        """Join hierarchical weight broadcasts for passes with no local rows."""
        num_passes = int(num_passes)
        if num_passes < 0:
            raise ValueError("streamed-SP8 transport-only pass count must be >= 0")
        if num_passes == 0:
            return
        if getattr(self, "_dp8_prefill", False):
            raise RuntimeError("DP8 requires run_streamed_sp8_empty_prefill_pass with the EP stride")
        if not self.streamed_sp8_requires_global_pass_alignment():
            raise RuntimeError(
                "streamed-SP8 transport-only prefill is only valid for "
                "hierarchical GDR"
            )
        if self._streamed_sp8_buffer is None:
            raise RuntimeError(
                "streamed-SP8 transport-only prefill requires an initialized "
                "layer buffer"
            )
        for _ in range(num_passes):
            self._streamed_sp8_buffer.participate_empty_prefill_pass()

    def run_resident_ep_collective_only_prefill(self):
        """Join one resident-EP prefill pass with zero local rows.

        A resident-EP prefill pass issues, per MoE layer and in layer order,
        the EP-world all_gathers and all_reduce inside ``resident.forward``;
        everything else in the pass is node-local. A rank whose admission
        wave has fewer micro-batches than the global maximum (or none) joins
        those collectives here so its resident experts keep serving the other
        ranks' tokens — the caller runs the worker's rank-count sync first,
        exactly as a real pass does before its forward.
        """
        if not self._resident_ep_built or self.model is None:
            raise RuntimeError(
                "resident-EP collective-only prefill needs the resident shard"
            )
        hidden = int(self.loaded_model_config.hidden_size)
        device = self.engine_config.Basic_Config.device_torch
        empty = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            resident = getattr(moe, "_resident_ep_moe", None) if moe is not None else None
            if resident is None:
                continue
            # TP-sharded latent projections apply down_proj to the TP group's
            # (here empty) replicated rows; the collective shapes still follow
            # the synced per-rank count, so an empty group is a valid pass.
            resident.forward(
                empty, moe.gate,
                x_group=empty if resident.latent_tp_size > 1 else None,
            )

    def _dp8_kda_slots(self) -> int:
        """Planned DP8 prefill KDA state slots (per rank, incl. prefix segments)."""
        from .planner import K31_DP8_KDA_SLOTS

        gpu_buf = getattr(
            getattr(self, "engine_config", None), "GPU_Buffer_Config", None
        )
        planned = getattr(gpu_buf, "dp8_prefill_kda_slots", None)
        if planned is None:
            return K31_DP8_KDA_SLOTS
        slots = int(planned)
        if slots < 1:
            raise ValueError(
                "GPU_Buffer_Config.dp8_prefill_kda_slots must be positive, "
                f"got {planned!r}"
            )
        return slots

    def prefill_sequence_limits(self):
        """Return the persistent KDA-state capacity available to prefill.

        The prefill token cap bounds temporary activation/scratch work. KDA
        state is different: one slot is retained for each sequence until it
        completes or is evicted, so the scheduler must not admit more local
        sequences than the fixed GPU pool can retain. With TP8 KDA, each
        sequence is replicated across the eight ranks in one node-local
        attention group; expose the free-slot count as a node limit. The
        manager is absent before the first model build, so the configured
        capacity is the available capacity at initial admission.
        """
        if getattr(self, "_dp8_prefill", False):
            free = self._dp8_kda_slots()
            if self._dp8_active:
                free = self.get_prefill_kda_state_manager().get_stats().num_free_state_items
            return {"max_sequences_per_rank": max(0, free - self._kda_segment_slots)}
        available = self._kda_pool_slots
        state_manager = getattr(KimiLinearKDAWrapper, "state_manager", None)
        if state_manager is not None:
            available = min(
                available,
                state_manager.get_stats().num_free_state_items,
            )
        # The planner sizes the pool as ``sequence_slots + 1`` (planner.py:
        # kda_state_slots), where the extra slot is decode-graph scratch, NOT
        # user capacity. Nothing else reserves it, so reporting the whole pool
        # let admission fill every slot: with a 193-slot pool the scheduler was
        # told "193 free", selected 193 sequences for the node, and prefill died
        # with "Insufficient free KDA state items" because the scratch slot had
        # been consumed. Hold it back here, where capacity is reported.
        available -= _KDA_GRAPH_SCRATCH_SLOTS + self._kda_segment_slots
        available = max(0, int(available))
        if self._attn_tp_size > 1:
            return {"max_sequences_per_node": available}
        return {"max_sequences_per_rank": available}

    @staticmethod
    def _iter_non_expert_modules(root):
        """Yield modules under ``root``, skipping routed ``experts`` lists.

        Routed-expert containers hold tens of thousands of meta submodules
        (e.g. 92 x 896 x 4) that never own prefill tiling or KDA segment
        attributes. Skipping them visits the exact same non-expert set
        (~500 modules, including DP8-swapped attention/MLP bindings) without
        the O(E * L) Python walk on every phase switch.
        """
        stack = [root]
        seen = set()
        while stack:
            mod = stack.pop()
            mod_id = id(mod)
            if mod_id in seen:
                continue
            seen.add(mod_id)
            yield mod
            children = getattr(mod, "_modules", None)
            if not children:
                continue
            is_moe = hasattr(mod, "experts") and hasattr(mod, "gate")
            for name, child in children.items():
                if child is None:
                    continue
                if is_moe and name == "experts":
                    continue
                stack.append(child)

    def _keep_mixed_comm_mapped_across_prefill(self) -> bool:
        """Whether the planner proved K3 headroom to keep mixed_comm mapped in prefill."""
        config = getattr(self, "engine_config", None)
        batching = getattr(config, "Module_Batching_Config", None)
        return bool(getattr(batching, "mixed_comm_persistent_across_prefill", False))

    def _set_prefill_memory_tiling(self, enabled, *, token_tile, kda_segment=None):
        """Bound K3 prefill temporaries for resident-EP and streamed-SP8.

        ``token_tile`` is the row tile for the norms and the dense/shared
        FFNs.  Resident-EP keeps 512.  Streamed-SP8 passes 8,192, the FFN's
        validated even tiler: at exact 64K a 512-row tile issued about
        10,000 launches per layer for the shared expert and ran it 3.6x
        slower than the same GEMMs in isolation, to save about 250 MiB of
        scratch. Only resident EP/TP needs a tighter KDA bound. Streamed
        prefill unmaps the resident shard before allocating its buffers.
        """
        if self.model is None:
            return
        tile = int(token_tile) if enabled else None
        for module in self._iter_non_expert_modules(self.model):
            if hasattr(module, "_resident_prefill_token_tile"):
                module._resident_prefill_token_tile = tile
            if hasattr(module, "_resident_prefill_segment_tokens"):
                module._resident_prefill_segment_tokens = (
                    kda_segment if enabled else None
                )
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            dense = getattr(layer, "mlp", None)
            if dense is not None:
                dense._resident_prefill_token_tile = tile
            shared = getattr(moe, "shared_experts", None) if moe is not None else None
            if shared is not None:
                shared._resident_prefill_token_tile = tile

    def _set_resident_ep_prefill_enabled(self, enabled):
        """Route K3 MoE through resident EP in prefill and compact its scratch."""
        if not enabled:
            from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
                ResidentEPMXFP4MoELayer,
            )
            ResidentEPMXFP4MoELayer.release_prefill_output()
        self._set_prefill_memory_tiling(enabled, token_tile=512, kda_segment=4096)
        if self.model is None:
            return
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                moe._resident_ep_prefill_enabled = bool(enabled)
                resident = getattr(moe, "_resident_ep_moe", None)
                if resident is not None:
                    resident.compact_dispatch = bool(enabled)
                    chunk_rows = int(getattr(
                        self.engine_config.Module_Batching_Config,
                        "k3_resident_prefill_chunk_rows", 0,
                    ) or 0)
                    if chunk_rows > 0:
                        resident.compact_large_pass_rows = chunk_rows

    def _reset_model_attached_state(self):
        """Forget what was attached to a model this instance no longer owns.

        ``_build_model`` runs again whenever the phase instances are rebuilt:
        the worker's ``deep_free_model_memory()`` drops the model, and the next
        ``configure_prefill`` / ``configure_decoding`` finds ``self.model is
        None`` and builds a new one. Everything the configure steps attach
        lives ON that model's modules — the resident-EP shard hangs off
        ``layer.block_sparse_moe._resident_ep_moe``, the streamed-SP8 buffer
        off the MoE blocks and the attention modules, and a captured decode
        graph swaps their ``forward`` methods and bakes their addresses — so a
        freshly built model starts with none of it.

        The flags that record "already attached" are therefore claims about the
        PREVIOUS model and must not outlive it. With ``_resident_ep_built``
        left True across the rebuild, ``configure_decoding``'s
        ``_init_resident_ep_decode()`` returned early, the new model's MoE
        blocks kept no resident layer, and decode fell through to the streamed
        expert wrapper — whose decode weight-copy task is deliberately empty
        under resident EP — so ``core_engine.get_weights`` had nothing staged
        and every rank raised ``GPU_Weight_Buffer get_weights()`` at the
        SECOND prefill->decode switch. The first switch worked because the
        shard was genuinely built there.

        Releasing is not this function's job: the owners run before the
        rebuild (``deep_free_model_memory`` on the worker side,
        ``_release_resident_ep_decode`` / ``_release_streamed_sp8_prefill``
        here). This drops only the bookkeeping that refers to dead modules, so
        each phase instance stages what it needs at its own build.
        """
        if self._resident_ep_moes:
            raise RuntimeError(
                "Kimi-K3 model rebuild with the previous model's resident EP "
                f"shard still attached to {len(self._resident_ep_moes)} MoE "
                "blocks: the decode exit never retired it, so the new build "
                "would attach beside layers of a model nobody serves"
            )
        if self._resident_ep_arena is not None and self._resident_ep_arena.is_mapped:
            raise RuntimeError(
                "Kimi-K3 model rebuild with the resident EP arena still "
                "mapped: the decode exit never released its HBM"
            )
        # The shard record and its arena are process-lifetime and survive
        # the rebuild; the next build maps the arena and attaches new
        # resident layers over the same rows.
        self._resident_ep_built = False
        self._streamed_sp8_buffer = None
        # The instance tuples hold the dead model; publishing them again is
        # the next configure's job.
        self.prefill_instance = None
        self.decode_instance = None
        self._active_phase = None
        # Restores the old model's forwards and drops its captured buckets;
        # None-safe, so the first build is a no-op.
        self.release_decode_graph()
        # The FP32 combine output of the previous model's last resident prefill
        # is class-level, so nothing above drops it: a new model's passes
        # reserve their own (``prepare_prefill_output``), and holding the dead
        # pass's buffer across every rebuild is a per-switch leak.
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )

        ResidentEPMXFP4MoELayer.release_prefill_output()

    def _assert_resident_ep_attached(self):
        """The resident shard must be ON the live model when the flag says so.

        ``_resident_ep_built`` is a claim, and the claim is cheap to check: the
        resident layer is an attribute of every MoE block. Checking it where
        the build is skipped turns a stale flag into a named lifecycle error
        instead of a weight-buffer failure three layers down in the decode MoE.
        """
        if self.model is None:
            raise RuntimeError(
                "resident-EP decode shard is marked built while this strategy "
                "manager holds no model; the flag outlived its model"
            )
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is None:
                continue
            if getattr(moe, "_resident_ep_moe", None) is None:
                raise RuntimeError(
                    "resident-EP decode shard is marked built but the live "
                    "model's MoE blocks carry no resident layer: the flag "
                    "survived a model rebuild, so decode would fall through "
                    "to the streamed expert path with no staged weights"
                )
            return

    def _expert_store_is_shuffled(self):
        """True iff the startup pass rewrites the host expert store into
        trtllm-gen shuffled bytes: an MXFP4 model whose decode-MoE impl is not
        marlin. The pass itself and every reader of the store (the decode
        shard build and the streamed prefill) consult this one predicate."""
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
            is_shuffled_native_fp4_impl,
        )

        from .k3.mxfp4_expert import is_mxfp4_quantized
        if not is_mxfp4_quantized(self.loaded_model_config):
            return False
        batching = self.engine_config.Module_Batching_Config
        return is_shuffled_native_fp4_impl(
            getattr(batching, "k3_moe_decode_impl", "marlin"))

    def shuffle_expert_store_if_needed(self, shm_name):
        """Startup pass: rewrite the SHM MXFP4 expert slots from the raw
        disk layout to the trtllm-gen shuffled layout for this launch's
        sharding. Runs once per weights SHM generation; both phases
        afterwards read shuffled bytes with zero transformation.
        """
        cfg = self.loaded_model_config
        if not self._expert_store_is_shuffled():
            return None
        batching = self.engine_config.Module_Batching_Config
        layout = getattr(batching, "expert_weight_layout", "marlin")
        if layout != "native":
            raise RuntimeError(
                "expert store shuffle requires the raw native disk layout; "
                f"got expert_weight_layout={layout!r}")
        from batchgen.ops.moe.expert_store_shuffle import (
            shuffle_expert_store_inplace,
        )
        # From the config, not the model object: the pass runs in startup
        # before the first phase_enter builds the model. first_k_dense_replace
        # layers at the front are dense MLP; every later layer is MoE.
        moe_layers = list(range(
            int(cfg.first_k_dense_replace), int(cfg.num_hidden_layers)))
        return shuffle_expert_store_inplace(
            self.core_engine.get_tensor,
            moe_layers,
            require_num_routed_experts(cfg),
            self.engine_config.Basic_Config.device_torch,
            self._comm,
            self.world_size,
            self.global_rank,
            # Recorded in the store marker only (the store is always shuffled
            # whole-expert); read from the resolved layout, its one carrier.
            moe_layout=(
                "tp" if self._decode_moe_mode() == "resident_tp" else "ep"),
            shm_name=shm_name,
        )

    def _release_resident_ep_decode(self):
        """Return the phase-inactive resident shard's HBM before streamed prefill.

        A world16 K3 rank's resident MXFP4 EP shard occupies about 84 GiB. It
        is never read by streamed-SP8 prefill, whose experts arrive through
        the layer ring, so retaining both copies forces exact-64K prompts into
        one-sequence model passes. The shard lives in the fixed-address arena:
        unmapping it returns the physical memory while the rows keep their
        virtual addresses, so the resident layers, their pointer tables and
        the decode graphs that baked them are all kept. The next decode build
        (``_init_resident_ep_decode``) maps the arena and refills the rows.
        Retiring the decode instance is ``_retire_resident_ep_decode``.
        """
        # Class-level, so it belongs to the PASS that allocated it and not to
        # any model instance: it must go back whether or not a shard is
        # currently attached. Keeping this above the flag check is load-bearing
        # — once a rebuild clears the flag (``_reset_model_attached_state``),
        # everything below is skipped, and leaving the FP32 combine
        # output of a finished prefill mapped would be a per-switch leak.
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )

        ResidentEPMXFP4MoELayer.release_prefill_output()
        if not self._resident_ep_built:
            return 0

        released_bytes = 0
        released_layers = 0
        for moe in self._resident_ep_moes:
            resident = getattr(moe, "_resident_ep_moe", None)
            if resident is None:
                continue
            released_bytes += self._resident_layer_nbytes(resident)
            released_layers += 1

        # The last decode step (eager or a graph replay) may still be reading
        # the rows on the device; unmapping under it is an illegal access.
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.engine_config.Basic_Config.device_torch)
        start = time.perf_counter()
        # Both MXFP4 backends hold only views of these routed-weight bytes.
        # Native scalar/activation parameters are small persistent auxiliaries;
        # retaining its weight pack does not retain a second weight allocation.
        self._resident_ep_arena.unmap()
        self._resident_ep_built = False
        if self.rank == 0:
            logging.info(
                "[K3_PREFILL_MOE] released resident decode shards: "
                "%d layers, %.2f GiB (arena unmapped in %.3fs; rows, pointer "
                "tables and decode graphs kept)",
                released_layers,
                released_bytes / (1024 ** 3),
                time.perf_counter() - start,
            )
        return released_bytes

    @staticmethod
    def _resident_layer_nbytes(resident):
        """Resident weight bytes of one attached resident EP layer."""
        shard = getattr(resident, "shard", None)
        if shard is not None and hasattr(shard, "nbytes"):
            return int(shard.nbytes())
        total = 0
        for name in ("w13", "w2"):
            tensor = getattr(resident, name, None)
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def _retire_resident_ep_decode(self):
        """Retire the decode instance's resident state (decode RETIRE).

        Drops the decode graphs (they hold the model this instance served),
        returns the shard's HBM if it is still mapped and detaches the
        resident layers from the MoE blocks. The arena reservation and the
        shard record outlive the instance: a rebuilt model attaches new
        resident layers over the same rows (``_init_resident_ep_decode``).
        A no-op when nothing is attached.
        """
        self.release_decode_graph()
        self._release_resident_ep_decode()
        for moe in self._resident_ep_moes:
            moe._resident_ep_moe = None
        self._resident_ep_moes = []
        # A parked partition keeps its reservation but no retired model.
        for mode, (arena, shards, _) in getattr(self, "_parked_resident", {}).items():
            self._parked_resident[mode] = (arena, shards, [])

    def _set_streamed_sp8_prefill_enabled(self, enabled):
        self._set_prefill_memory_tiling(enabled, token_tile=8192)
        if self.model is None:
            return
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                moe._streamed_sp8_prefill_enabled = bool(enabled)

    def _streamed_sp8_attention_modules(self):
        """The UNDERLYING attention module of every layer.

        ``self_attn`` is the streaming wrapper by the time prefill is
        configured, but the serving methods that run the TP all-reduce are
        installed on the module it wraps, so the launch-order callback the
        streamed-SP8 schedule needs has to live there too.
        """
        if self.model is None:
            return
        for layer in self.model.model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            yield getattr(attn, "module", attn)

    def get_decode_kda_state_manager(self):
        if self._decode_kda_manager is not None:
            return self._decode_kda_manager
        return KimiLinearKDAWrapper.state_manager

    def get_prefill_kda_state_manager(self):
        return KimiLinearKDAWrapper.state_manager

    def _bind_dp8_prefill(self):
        """Park exact decode objects, including live sequence maps and graph views."""
        from batchgen.cuda_graph.vmm_arena import VmmArena

        from .dp8_weights import build_dp8_prefill_bundle, dp8_arena_bytes

        if self._dp8_active:
            return
        dp8_slots = self._dp8_kda_slots()
        owner = KimiLinearKDAWrapper
        decode = owner.state_manager
        cfg = self.loaded_model_config
        if decode is None or decode.config.num_heads * self._attn_tp_size != cfg.kda_num_heads:
            raise RuntimeError("DP8 prefill requires the persistent TP8 KDA state pool")
        indices = list(owner.layer_pools)
        if indices != [i for i in range(cfg.num_hidden_layers) if cfg.is_kda_layer(i)]:
            raise RuntimeError("DP8 requires the configured KDA layer order")
        fields = ("state_manager", "slot_manager", "layer_pools", "_pool_levels")
        self._decode_kda_manager = decode
        self._decode_bindings = [(owner, name, getattr(owner, name)) for name in fields]
        try:
            if self._dp8_arena is None:
                arena_bytes = dp8_arena_bytes(self, dp8_slots)
                self._dp8_arena = VmmArena(
                    decode.device, arena_bytes,
                    # The tail chunk is exact at VMM granularity, so larger
                    # chunks waste zero HBM and reduce driver map/unmap calls.
                    chunk_bytes=8 << 30,
                )
                if self.rank == 0:
                    user_per_rank = max(0, dp8_slots - self._kda_segment_slots)
                    logging.info(
                        "[K3_DP8] allocated DP8 prefill arena: dp8_kda_slots=%d "
                        "(%d seqs/rank, %d/wave), arena=%.2fGiB",
                        dp8_slots,
                        user_per_rank,
                        user_per_rank * self.world_size,
                        arena_bytes / (1024 ** 3),
                    )
            self._dp8_arena.map()
            if self._dp8_bundle is None:
                owner.state_manager = owner._pool_levels = None
                owner.init_state_pools(
                    indices, num_slots=dp8_slots, num_heads=cfg.kda_num_heads,
                    head_dim=cfg.kda_head_dim, conv_width=cfg.kda_conv_size,
                    proj_size=cfg.kda_num_heads * cfg.kda_head_dim,
                    recurrent_layout=decode.recurrent_layout, device=decode.device,
                    dtype=torch.bfloat16, arena=self._dp8_arena,
                )
                self._dp8_prefill_kda_state = {name: getattr(owner, name) for name in fields}
                for obj, name, original in self._decode_bindings:
                    setattr(obj, name, original)
                self._dp8_bundle = build_dp8_prefill_bundle(self, self._dp8_arena)

            prefill = self._dp8_prefill_kda_state["state_manager"]
            scratch = prefill._recurrent_state_backing.view(torch.uint8).view(-1)
            self._dp8_bundle.refill(self._attn_tp_group, scratch)
            prefill.reset_after_remap()
            for name, value in self._dp8_prefill_kda_state.items():
                setattr(owner, name, value)
            for obj, name, replacement in self._dp8_bundle.bindings:
                self._decode_bindings.append((obj, name, getattr(obj, name)))
                setattr(obj, name, replacement)
            for moe in self._dp8_moes():
                self._decode_bindings.append((moe, "attn_tp_size", moe.attn_tp_size))
                moe.attn_tp_size = 1
                moe._streamed_sp8_local_rows_pad = None
            self._dp8_active = True
        except Exception:
            self._restore_decode_bindings()
            if self._dp8_bundle is None:
                self._retire_dp8_prefill()
            raise

    def _restore_decode_bindings(self):
        if self._decode_bindings:
            for obj, name, original in reversed(self._decode_bindings):
                setattr(obj, name, original)
        self._decode_bindings = None
        self._decode_kda_manager = None
        arena = self._dp8_arena
        if arena is not None and arena.is_mapped:
            if arena.device.type == "cuda":
                torch.cuda.synchronize(arena.device)
            arena.unmap()
        self._dp8_active = False

    def _retire_dp8_prefill(self):
        self._restore_decode_bindings()
        self._dp8_bundle = self._dp8_prefill_kda_state = None
        if self._dp8_arena is not None:
            self._dp8_arena.close()
            self._dp8_arena = None

    def _dp8_moes(self):
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None and getattr(moe, "experts", None) is not None:
                yield moe

    def set_streamed_sp8_local_rows_pad(self, local_rows_pad: int | None):
        """Set the EP-wide maximum local rows for one DP8 forward, or clear it."""
        if not self._dp8_active:
            if local_rows_pad is None:
                return
            raise RuntimeError("EP row padding requires active DP8 prefill")
        if local_rows_pad is not None and (type(local_rows_pad) is not int or local_rows_pad < 0):
            raise ValueError("local_rows_pad must be a non-negative integer")
        for moe in self._dp8_moes():
            moe._streamed_sp8_local_rows_pad = local_rows_pad

    @torch.inference_mode()
    def run_streamed_sp8_empty_prefill_pass(self, local_rows_pad: int):
        """Participate in every expert load and collective without any local tokens."""
        if local_rows_pad is None:
            raise ValueError("empty DP8 pass requires local_rows_pad")
        self.set_streamed_sp8_local_rows_pad(local_rows_pad)
        try:
            empty = torch.empty(
                (0, self.loaded_model_config.hidden_size), dtype=torch.bfloat16,
                device=self.engine_config.Basic_Config.device_torch,
            )
            for moe in self._dp8_moes():
                moe(empty)
        finally:
            self.set_streamed_sp8_local_rows_pad(None)

    def _release_streamed_sp8_prefill(self):
        try:
            if self._streamed_sp8_buffer is not None:
                self._streamed_sp8_buffer.close()
        finally:
            if self.model is not None:
                for layer in self.model.model.layers:
                    moe = getattr(layer, "block_sparse_moe", None)
                    dense = getattr(layer, "mlp", None)
                    if dense is not None:
                        for name in (
                            "_streamed_sp8_row_group",
                            "_streamed_sp8_profiler",
                        ):
                            if hasattr(dense, name):
                                delattr(dense, name)
                    for norm in (
                        getattr(layer, "self_attention_res_norm", None),
                        getattr(layer, "mlp_res_norm", None),
                    ):
                        if norm is None:
                            continue
                        for name in (
                            "_streamed_sp8_row_group",
                            "_streamed_sp8_order_wait",
                            "_streamed_sp8_profiler",
                            "_streamed_sp8_profile_name",
                            "_streamed_sp8_layer_idx",
                            "_streamed_sp8_keep_sharded",
                        ):
                            if hasattr(norm, name):
                                delattr(norm, name)
                    if moe is not None:
                        moe._streamed_sp8_prefill_enabled = False
                        moe._streamed_sp8_moe = None
                        for name in (
                            "_streamed_sp8_sharded_carry",
                            "_streamed_sp8_global_rows",
                            "_streamed_sp8_local_rows_pad",
                        ):
                            if hasattr(moe, name):
                                delattr(moe, name)
                        shared = getattr(moe, "shared_experts", None)
                        if (
                            shared is not None
                            and hasattr(shared, "_streamed_sp8_profiler")
                        ):
                            del shared._streamed_sp8_profiler
                output_norm = getattr(
                    self.model.model, "output_attn_res_norm", None
                )
                if output_norm is not None:
                    for name in (
                        "_streamed_sp8_row_group",
                        "_streamed_sp8_order_wait",
                        "_streamed_sp8_profiler",
                        "_streamed_sp8_profile_name",
                        "_streamed_sp8_keep_sharded",
                    ):
                        if hasattr(output_norm, name):
                            delattr(output_norm, name)
            # Drop the callback with the buffer it closes over: decode reaches
            # the SAME ``_reduce_mla_tp_output`` helper, and a stale reference
            # there would park its all-reduce on a torn-down handshake. This
            # cleanup is required even when close() surfaces an ingress error.
            for module in self._streamed_sp8_attention_modules():
                for name in (
                    "_streamed_sp8_order_wait",
                    "_streamed_sp8_profiler",
                    "_streamed_sp8_output_row_shard",
                ):
                    if hasattr(module, name):
                        delattr(module, name)
            self._streamed_sp8_buffer = None
            # Drop temporary full-latent prefill modules AFTER clearing
            # moe._streamed_sp8_moe references so all memory returns to CUDA.
            self._drop_streamed_full_latent_projections()
            self._restore_decode_bindings()

    def _bind_decode_tp_all_reduce(self, all_reduce):
        # A model instance can be reused by both phases. Bind the transport at
        # phase entry so prefill always uses its existing NCCL collective.
        tp_comm = getattr(self, "_decode_tp_comm", None)
        mixed = getattr(tp_comm, "mixed_comm", None)
        fused = None
        if all_reduce is not None and mixed is not None and mixed.supports_gemm_all_reduce:
            fused = mixed.gemm_all_reduce
        embed = getattr(self.model.model, "embed_tokens", None)
        if embed is not None:
            embed._decode_tp_all_reduce = all_reduce
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None:
            lm_head._decode_tp_all_gather_fp32 = (
                tp_comm.all_gather_fp32
                if (
                    all_reduce is not None
                    and tp_comm is not None
                    and getattr(tp_comm, "supports_moe_dispatch_gather", False)
                )
                else None
            )
        for module in self._streamed_sp8_attention_modules():
            module._decode_tp_all_reduce = all_reduce
            module._decode_tp_gemm_all_reduce = fused if getattr(module, "attn_tp_size", 1) > 1 else None
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                moe._decode_tp_all_reduce = all_reduce
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                mlp._decode_tp_all_reduce = all_reduce
                mlp._decode_tp_gemm_all_reduce = fused if getattr(mlp, "_tp_size", 1) > 1 else None
                if mlp._decode_tp_gemm_all_reduce is not None and mlp.config.hidden_act == "situ":
                    if not hasattr(mlp, "_unfused_dense_forward"):
                        mlp._unfused_dense_forward = mlp.forward
                        mlp.forward = types.MethodType(dense_decode_serving, mlp)
                elif hasattr(mlp, "_unfused_dense_forward"):
                    mlp.forward = mlp._unfused_dense_forward
                    del mlp._unfused_dense_forward

    def prepare_resident_ep_prefill_output(self, num_global):
        """Reserve the reusable global FP32 combine output before expert HBM."""
        if not self.prefill_uses_resident_ep():
            return
        hidden_size = self.loaded_model_config.routed_expert_hidden_size
        if hidden_size is None:
            raise RuntimeError(
                "resident-EP prefill output requires LatentMoE hidden size"
            )
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )
        output = ResidentEPMXFP4MoELayer.prepare_prefill_output(
            num_global,
            hidden_size,
            self.engine_config.Basic_Config.device_torch,
        )
        logging.info(
            "[K3_PREFILL_MOE] preallocated FP32 output shape=%s bytes=%s",
            tuple(output.shape),
            output.numel() * output.element_size(),
        )

    def _build_weight_copy_task(self, skip_routed_experts: bool = False):
        """Modules the copy engine must stream (host-offloaded), in layer-major
        ascending order.

        ``skip_routed_experts`` leaves ``routed_expert`` empty without walking
        the experts: a resident MoE phase serves every routed expert from its
        shard and clears that list anyway, so enumerating ~82K
        ``routed_expert_{L}_{E}`` names (92 MoE layers x every expert) on each
        phase switch would be pure waste.

        Each module TYPE has its own ring, so what matters is that the list for
        a type is in the order the consumer will request it — the producer
        drains its list front to front and the consumer blocks on the head. An
        out-of-order request either throws at once (a module already consumed
        in this pass) or ends in ``get_weights``' stall ``std::runtime_error``;
        it does not hang and it does not return the wrong module.

        Consumer order, per forward pass:
          * one ``attn_{L}`` or ``kda_attn_{L}`` per layer, L ascending, at the
            top of the decoder layer;
          * one ``shared_expert_{L}`` per MoE layer, L ascending;
          * all ``routed_expert_{L}_{E}``, E ascending within L, L ascending —
            ``moe_forward_serving`` runs the experts with tokens in this order
            and declares the 0-token ones skipped first, so the producer never
            waits on a slot that no consumer will request.

        With ``stream_all_modules`` off (the 48B default) the first three lists
        stay empty: those modules are resident and never touch the ring.
        """
        cfg = self.loaded_model_config
        task = {"attn": [], "kda_attn": [], "shared_expert": [],
                "routed_expert": []}
        for layer_idx in range(cfg.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            if self._stream_all_modules:
                if cfg.is_kda_layer(layer_idx):
                    task["kda_attn"].append(f"kda_attn_{layer_idx}")
                else:
                    task["attn"].append(f"attn_{layer_idx}")
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is None or moe.experts is None:
                continue
            if self._stream_all_modules and getattr(
                moe, "shared_experts", None
            ) is not None:
                task["shared_expert"].append(f"shared_expert_{layer_idx}")
            if skip_routed_experts:
                continue
            for e_idx in range(len(moe.experts)):
                # EP streams this rank's partition of whole experts; TP
                # streams every expert (the copy plan lands its slice).
                if (
                    self.prefill_uses_streamed_sp8()
                    and self._prefill_moe_scheme() == "ep"
                ):
                    per_rank = (
                        len(moe.experts) // self._streamed_expert_group_size
                    )
                    start = self._streamed_expert_group_rank * per_rank
                    end = start + per_rank
                    if not (start <= e_idx < end):
                        continue
                task["routed_expert"].append(
                    f"routed_expert_{layer_idx}_{e_idx}"
                )
        return task

    def configure_prefill(self):
        """Build the model if needed and switch to the selected prefill mode."""
        if self._is_k3:
            self._check_late_deepgemm_compiles("configure_prefill")
        if self.model is None:
            self._build_model()
        self._enter_prefill()
        if self._is_k3:
            self._prewarm_triton_kernels()
        return self._publish_prefill_instance()

    def _prewarm_triton_kernels(self):
        """Compile K3's reachable Triton keys before the first request.

        Startup reaches this from ``prepare_kimi_k3_startup`` on every rank,
        before readiness. It runs after ``_enter_prefill`` because the prefill
        mode sets the KDA segment cap, which is part of the planned shapes.
        Once per process (``triton_prewarm.prewarm_k3_triton_kernels``); later
        phase switches return at once. The node-local attention-TP ranks share
        one Triton cache directory, so they split the compiles and meet at a
        barrier on that group before every rank loads the full set.

        The KDA o_norm needs no deployment-derived row bound: serving runs
        it in fixed ``KDA_PREFILL_SEGMENT_TOKENS`` row blocks
        (``serving_modules._o_norm_segments``), so its reachable autotune
        keys derive from that constant alone — a config bound here can never
        cover an uncut call (observed 2026-11-16: a ~62K-token micro-batch
        compiled the NB=17 key after readiness while the bound said NB<=3).
        On Kimi-K3.1 the DSA indexer's decode keys are planned from the
        deployment the decode configure that ran first left behind
        (``_dsa_prewarm_deployment``).
        """
        if not torch.cuda.is_available():
            return
        from .triton_prewarm import prewarm_k3_triton_kernels

        basic = self.engine_config.Basic_Config
        buckets = list(getattr(basic, "decode_graph_buckets", None) or [])
        if not buckets:
            from .cuda_graph_segments import DEFAULT_DECODE_GRAPH_BUCKETS

            buckets = list(DEFAULT_DECODE_GRAPH_BUCKETS)
        part_index, part_count, barrier = 0, 1, None
        group = self._attn_tp_group
        if self._attn_tp_size > 1 and group is not None:
            import torch.distributed as dist

            if dist.is_initialized():
                part_index, part_count = self._attn_tp_rank, self._attn_tp_size
                device = torch.device(basic.device_torch)
                device_ids = (
                    [device.index] if device.index is not None else None
                )

                def _group_barrier():
                    dist.barrier(group=group, device_ids=device_ids)

                barrier = _group_barrier

        start = time.perf_counter()
        # The shape inventory reads the standalone Q weight for eager decode
        # and the packed Q/indexer slab for captured decode.
        prefill = []
        extra = {}
        try:
            if getattr(self, "_dp8_prefill", False):
                from .triton_prewarm import dp8_prefill_entries

                # Capture callbacks against full weights and scratch templates.
                # Inventory small-M GEMMs and graph kernels on the parked TP8
                # objects in the same process-wide prewarm invocation.
                extra["prefill_entries"] = dp8_prefill_entries(
                    self.model, self.loaded_model_config, buckets,
                )
                for obj, name, original in self._decode_bindings:
                    prefill.append((obj, name, getattr(obj, name)))
                    setattr(obj, name, original)
            else:
                self._bind_dsa_query_projections(decode=True)
            warmed = prewarm_k3_triton_kernels(
                self.model,
                self.loaded_model_config,
                decode_buckets=buckets,
                part_index=part_index,
                part_count=part_count,
                barrier=barrier,
                rank=self.global_rank,
                attn_tp_size=int(self._attn_tp_size),
                dsa_deployment=self._dsa_prewarm_deployment(buckets),
                **extra,
            )
        finally:
            for obj, name, module in reversed(prefill):
                setattr(obj, name, module)
            if not self._dp8_prefill:
                self._bind_dsa_query_projections(decode=False)
        if warmed:
            logging.info(
                "[K3_TRITON_WARMUP] rank=%s total wall=%.1fs",
                self.global_rank,
                time.perf_counter() - start,
            )

    def _dsa_prewarm_deployment(self, buckets):
        """The decode deployment facts the Kimi-K3.1 DSA kernel keys depend
        on, or None for a model without the indexer.

        * page size: the live GPU KV manager's when one is bound, else the
          engine config's deployment page size (the startup decode probe's
          source too); the dual coordinator keeps primary and aux equal;
        * context bound: the larger of the configured deployment length and
          the checkpoint's ``max_position_embeddings`` -- the verified
          length (``prepare_deployment``, after this prewarm) never exceeds
          it, and the DSA witnesses cover every page-table width below it;
        * decode rows: the per-rank decode cap ``configure_decoding`` was
          sized for (the K3 startup configures decode first), and at least
          the top graph bucket.
        """
        config = self.loaded_model_config
        dsa = getattr(config, "dsa", None)
        if dsa is None or dsa() is None:
            return None
        from .dsa_prewarm import KimiDsaDeployment

        basic = self.engine_config.Basic_Config
        manager_config = getattr(
            AttnWrapperBase.current_phase_state().gpu_paged_kv_manager,
            "config", None,
        )
        page_size = int(
            getattr(manager_config, "page_size_tokens", 0)
            or getattr(getattr(self.engine_config, "Device_Paged_KV_Config",
                               None), "page_size", 0)
            or 0
        )
        max_model_len = max(
            int(getattr(basic, "max_model_len", 0) or 0),
            int(getattr(config, "max_position_embeddings", 0) or 0),
        )
        max_rows = max(
            int(getattr(self, "padding_bsz", 0) or 0),
            max((int(b) for b in buckets), default=0),
        )
        return KimiDsaDeployment(page_size=page_size,
                                 max_model_len=max_model_len,
                                 max_decode_rows=max_rows,
                                 selected_counts=self._decode_kv_ownership() is not None)

    def arm_late_compile_guard(self):
        """Arm the Triton and DeepGEMM late-compile guards for good.

        The worker calls this as its rank reports ready; every kernel
        compiled after it is reported as late (``triton_prewarm``).
        """
        if not self._is_k3 or not torch.cuda.is_available():
            return
        from .triton_prewarm import arm_at_readiness

        arm_at_readiness(self.global_rank)

    def _check_late_deepgemm_compiles(self, where):
        """Log the DeepGEMM kernels compiled since readiness;
        ``debug_state.k3_triton_strict`` makes it raise."""
        if not torch.cuda.is_available():
            return
        from .triton_prewarm import check_late_deepgemm_compiles

        check_late_deepgemm_compiles(self.global_rank, where)

    def _enter_prefill(self):
        """Switch the built model to streamed, streamed-SP8 or resident-EP prefill.

        Re-entrant on the same model: a live streamed-SP8 buffer is kept and
        the weight-copy task is rebuilt deterministically, so the worker's
        installed H2D schedule fingerprint still matches. Returns stage
        timings in seconds.
        """
        start = time.perf_counter()
        self._active_phase = "prefill"
        self.loaded_model_config.phase = "prefill"
        if not self._dp8_prefill:
            self._bind_dsa_query_projections(decode=False)
        if getattr(self, "_decode_tp_comm", None) is not None:
            if not self._dp8_prefill:
                self._bind_decode_tp_all_reduce(None)
            _keep_mixed_comm = bool(
                getattr(
                    getattr(
                        getattr(self, "engine_config", None),
                        "Module_Batching_Config",
                        None,
                    ),
                    "mixed_comm_persistent_across_prefill",
                    False,
                )
            )
            if not self.prefill_uses_resident_ep() and not _keep_mixed_comm:
                self._decode_tp_comm.release_for_prefill()
        self.loaded_model_config.ep_size = (
            self.world_size if self.prefill_uses_resident_ep() else 1
        )
        phase_state.bind_phase(AttnWrapperBase, phase="prefill")
        phase_state.bind_phase(KimiLinearExpertWrapper, phase="prefill")
        # block_residual never outlives one decoder pass; drop anything a
        # previous (possibly aborted) pass left parked so the first prefill of
        # this phase starts from the seeded-at-layer-0 state.
        BlockResidualCarrier.reset()
        self.model.model.refresh_phase_weights()
        resident_prefill = self.prefill_uses_resident_ep()
        # A resident-EP prefill clears routed_expert below: never enumerate it.
        self.weight_copy_task = (
            self._build_weight_copy_task(skip_routed_experts=True)
            if resident_prefill else self._build_weight_copy_task()
        )
        copy_task_done = time.perf_counter()
        if resident_prefill:
            self._release_streamed_sp8_prefill()
            if self._stream_all_modules or self._attn_tp_size <= 1:
                raise RuntimeError(
                    "resident-EP prefill requires K3's resident TP attention "
                    "layout (attention_group_size>1, stream_all_modules=False)"
                )
            self._activate_resident_moe(self._prefill_layout_mode())
            self._set_resident_ep_prefill_enabled(True)
            self.weight_copy_task["routed_expert"] = []
            if self.rank == 0:
                logging.info(
                    "[K3_PREFILL_MOE] %s enabled, world=%d",
                    self._resident_mode, self.world_size,
                )
        elif self.prefill_uses_streamed_sp8():
            # EP spans the decode group. DP already owns its input rows.
            if (
                self._stream_all_modules
                or self._attn_tp_size <= 1
                or self._streamed_expert_group_size != self._attn_tp_size
            ):
                raise RuntimeError(
                    "streamed group-expert prefill requires K3's resident TP "
                    "attention layout with the expert group equal to the "
                    f"attention group (attention group {self._attn_tp_size}, "
                    f"expert group {self._streamed_expert_group_size}, "
                    f"stream_all_modules={self._stream_all_modules})"
                )
            self._set_resident_ep_prefill_enabled(False)
            self._release_resident_ep_decode()
            try:
                if getattr(self, "_dp8_prefill", False):
                    self._bind_dp8_prefill()
                self._init_streamed_sp8_prefill()
                self._set_streamed_sp8_prefill_enabled(True)
            except Exception:
                self._release_streamed_sp8_prefill()
                raise
            if self.rank == 0:
                logging.info(
                    "[K3_PREFILL_MOE] %s enabled: transport=%s, %s per rank, "
                    "streamed routed experts, node-local latent gather/FP32 "
                    "reduce-scatter, zero cross-node MoE activation collectives",
                    self._prefill_moe_mode,
                    self._distributed_weight_transport,
                    "whole experts of a 1/%d partition"
                    % self._streamed_expert_group_size
                    if self._prefill_moe_scheme() == "ep"
                    else "every expert at a 1/%d slice"
                    % self._streamed_expert_group_size,
                )
        else:
            self._release_streamed_sp8_prefill()
            self._set_resident_ep_prefill_enabled(False)
        moe_done = time.perf_counter()
        if hasattr(self, "_load_prefill_vision"):
            self._load_prefill_vision()
        return {
            "copy_task": copy_task_done - start,
            "moe_mode": moe_done - copy_task_done,
            "vision": time.perf_counter() - moe_done,
        }

    def _load_prefill_vision(self):
        """Attach the replicated BF16 tower only after releasing decode state."""
        vision = getattr(self.loaded_model_config, "vision_config", None)
        if vision is None or self.model.vision_tower is not None:
            return
        from .k3.tensor_map import K3_VISION_PREFIXES
        from .k3.vision import KimiK3VisionTower

        # Validate the complete host mapping before copying anything. Assigning
        # into a meta module avoids an extra initialized host or device copy.
        tower = KimiK3VisionTower(vision, device="meta").requires_grad_(False)
        weights = {
            name: value for name, value in self.skeleton_state_dict.items()
            if name.startswith(K3_VISION_PREFIXES)
        }
        tower.load_hf_weights(weights, assign=True)
        self.model.vision_tower = tower.eval().to(
            self.engine_config.Basic_Config.device_torch, non_blocking=True
        )

    def configure_decoding(self, padding_bsz=None, comm=None):
        """Build the model if needed and switch to decode phase.

        decode_moe_mode="resident_ep" (default, set by the planner):
        materialize the stacked EP shard once and return an EMPTY
        routed_expert copy task — the worker then never starts the decode
        H2D streamer (batchgen_worker._load_decode_model gates on a
        non-empty routed_expert list). "streamed": legacy pure-DP streaming,
        identical to prefill.
        """
        if (
            self._distributed_weight_sharded
            and not self._decode_moe_is_resident()
        ):
            raise RuntimeError(
                "distributed K3 host weights require a resident decode MoE; "
                "streamed decode would replace the preserved streamed-SP8 "
                "prefill schedule"
            )
        if self._stream_all_modules:
            # Decode under stream_all_modules is NOT wired: the worker starts
            # the decode H2D streamer only when the routed_expert task is
            # non-empty (_load_decode_model), and decode_moe_mode="resident_ep"
            # empties it below — so nothing would ever refill the attn /
            # kda_attn / shared_expert rings and every persistent=False
            # wrapper would die on get_weights' stall throw. Fail here,
            # loudly, instead of at that timeout 93 layers deep.
            raise NotImplementedError(
                "stream_all_modules is a PREFILL-only path (M-PR-6). Decode "
                "needs a decode-phase H2D streamer for attn/kda_attn/"
                "shared_expert, which does not exist. Run prefill-only "
                "(max_tokens=1 still enters decode today — see PREFILL_PLAN "
                "C4) or turn the flag off."
            )
        if self._is_k3:
            self._check_late_deepgemm_compiles("configure_decoding")
        if comm is not None:
            self._comm = comm
        if padding_bsz is not None:
            # The per-rank decode cap this configure was sized for; the startup
            # decode probe refuses any width above it.
            self.padding_bsz = int(padding_bsz)
        build_seconds = 0.0
        if self.model is None:
            # The rebuild drops the streamed-SP8 buffer reference without
            # closing it, so close it first.
            self._release_streamed_sp8_prefill()
            build_start = time.perf_counter()
            self._build_model()
            build_seconds = time.perf_counter() - build_start
        stages = self._enter_decoding()
        # Stage timings on every rank: r29 (2x8 H200) showed node 1 reaching
        # the resident shard build 36 s after entering configure_decoding
        # (node 0: 7 s) with nothing logged in between.
        logging.info(
            "[K3] configure_decoding rank %s: release_streamed=%.1fs "
            "build/copy_task=%.1fs resident_ep=%.1fs decode_graph=%.1fs",
            self.global_rank,
            stages["release_streamed"],
            build_seconds + stages["copy_task"],
            stages["resident_ep"],
            stages["decode_graph"],
        )
        return self._publish_decode_instance()

    def _enter_decoding(self):
        """Switch the built model to decode.

        Releases the streamed-SP8 prefill state, makes the resident EP shard
        live when it is not (first build: carve the arena; every later build:
        map it and refill the same rows), and installs the decode graph
        adapter, or keeps the one a kept decode instance already owns (its
        graphs bake the shard's fixed addresses). Returns stage timings in
        seconds.
        """
        if (self._dp8_prefill and self._dp8_active
                and self.get_prefill_kda_state_manager().sequence_state_items):
            raise RuntimeError("Offload and free live DP8 KDA states before entering decode")
        self.model.vision_tower = None
        self._active_phase = "decode"
        self.loaded_model_config.phase = "decode"
        _t0 = time.perf_counter()
        self._release_streamed_sp8_prefill()
        if not self._dp8_prefill:
            self._bind_dsa_query_projections(decode=True)
        if getattr(self, "_decode_tp_comm", None) is not None:
            _keep_mixed_comm = bool(
                getattr(
                    getattr(
                        getattr(self, "engine_config", None),
                        "Module_Batching_Config",
                        None,
                    ),
                    "mixed_comm_persistent_across_prefill",
                    False,
                )
            )
            mixed = getattr(self._decode_tp_comm, "mixed_comm", None)
            if not _keep_mixed_comm or (mixed is not None and mixed.mapped is not True):
                self._decode_tp_comm.restore_for_decode()
            self._bind_decode_tp_all_reduce(self._decode_tp_comm.all_reduce)
        _t1 = time.perf_counter()
        self._set_resident_ep_prefill_enabled(False)
        phase_state.bind_phase(AttnWrapperBase, phase="decode")
        phase_state.bind_phase(KimiLinearExpertWrapper, phase="decode")
        BlockResidualCarrier.reset()
        self.model.model.refresh_phase_weights()
        resident_decode = self._decode_moe_is_resident()
        # A resident decode MoE streams no routed expert: never enumerate them.
        self.weight_copy_task = (
            self._build_weight_copy_task(skip_routed_experts=True)
            if resident_decode else self._build_weight_copy_task()
        )
        _t2 = time.perf_counter()
        if resident_decode:
            # EP or TP: _init_resident_ep_decode builds the shard of the
            # resolved scheme. Resident shards serve every routed expert:
            # decode streams nothing, so the copy engine gets no decode
            # expert tasks.
            self._activate_resident_moe(self._decode_moe_mode())
            self.weight_copy_task["routed_expert"] = []
        _t3 = time.perf_counter()
        self._init_decode_graph()
        return {
            "release_streamed": _t1 - _t0,
            "copy_task": _t2 - _t1,
            "resident_ep": _t3 - _t2,
            "decode_graph": time.perf_counter() - _t3,
        }

    def _decode_moe_is_resident(self):
        """Whether the resolved decode MoE slot keeps its experts resident.

        Residency, not the scheme name, is what the decode build, the copy
        schedule and instance reuse decide on: a resident EP and a resident TP
        slot both build a shard and stream nothing. Read from the layout (K5).
        """
        from batchgen.contracts.parallel_declaration import RESIDENCY_RESIDENT

        return (
            self.engine_config.Basic_Config.server_layout.decode.moe.residency
            == RESIDENCY_RESIDENT
        )

    def _decode_moe_mode(self):
        """The decode MoE mode of the RESOLVED LAYOUT.

        K5: the per-phase layout the planner resolved is the only carrier of a
        scheme or a width, so the mode is read back from it rather than from a
        second config string. "resident_ep", "resident_tp", "streamed" and
        "streamed_sp8" are the named slots; an unmapped slot raises.
        """
        from batchgen.models.moonshotai.kimi_linear.planner import (
            decode_moe_mode_of_layout,
        )

        layout = getattr(
            self.engine_config.Basic_Config, "server_layout", None
        )
        if layout is None:
            raise ValueError(
                "the decode MoE mode comes from the planner-resolved server "
                "layout, which is missing from Basic_Config: the initializer "
                "must resolve it before the manager is built (K5)"
            )
        return decode_moe_mode_of_layout(layout)

    def _decode_graph_mode(self):
        """Planner-set decode CUDA-graph mode (config-driven, no env vars):
        "eager" (default until M5.5), "graph" or "compare"."""
        return getattr(self.engine_config.Basic_Config, "decode_graph_mode",
                       "eager")

    def _init_decode_graph(self):
        """Install the Phase-A decode CUDA-graph adapter (M5.2), if asked for.

        Per-layer attention spans and, for K3 resident-MXFP4, the companion
        grouped-MoE segments are captured by the adapter. The worker invokes
        ``prewarm_decode_graphs`` after binding the real GPU KV manager so the
        first measured decode forward does not pay capture/setup time. See
        cuda_graph_segments.py for the capture-structure rationale.
        """
        mode = self._decode_graph_mode()
        kv = getattr(self, "_decode_kv_shard", None)
        if kv is not None and kv.needs_lse:
            cfg = self.loaded_model_config
            batching = self.engine_config.Module_Batching_Config
            max_rows = max(512, int(batching.MoE_decoding_micro_batch_size))
            for capture in ((False,) if mode == "off" else (False, True)):
                kv.prepare_combine_workspace(
                    max_rows, cfg.num_attention_heads, cfg.kv_lora_rank, torch.bfloat16,
                    capture=capture,
                )
        if mode == "off":
            return
        # Install for "eager" too: the adapter then replays nothing (pure
        # pass-through to the wrapper path) but is present, so a batch-level
        # debug_state.kimi_decode_graph_mode can switch graph/compare/eager
        # on a live server — the project's debug-flag policy (cf.
        # glm5_moe_mode), instead of a cold restart per experiment. The
        # ladder is captured by the first prewarm in a captured mode, so
        # eager mode costs no capture time or memory.
        # "off" is the rollback escape that installs nothing at all.
        if self._decode_graph is not None:
            self._decode_graph.set_mode(mode)
            return
        from .cuda_graph_segments import KimiLinearDecodeGraph

        basic = self.engine_config.Basic_Config
        tp_comm = self._decode_tp_comm
        self._decode_graph = KimiLinearDecodeGraph(
            self.model,
            self.loaded_model_config,
            device=basic.device_torch,
            buckets=getattr(basic, "decode_graph_buckets", None),
            mode=mode,
            compare_every=getattr(basic, "decode_graph_compare_every", None),
            rank=self.rank,
            deepep_ll=bool(getattr(
                self.engine_config.Module_Batching_Config, "k3_deepep_ll", False)),
            capture_context=tp_comm.capture_context if tp_comm else None,
        )
        self._decode_graph.install()

    def _warmup_prefill_varlen(self, device) -> None:
        from batchgen.ops.attention.varlen_dispatch import varlen_attention_func

        cfg = self.loaded_model_config
        heads = cfg.num_attention_heads
        qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        q = torch.zeros((1, heads, qk_dim), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, heads, cfg.v_head_dim), dtype=torch.bfloat16, device=device)
        bounds = torch.tensor([0, 1], dtype=torch.int32, device=device)
        varlen_attention_func(
            q, q, v, cu_seqlens_q=bounds, cu_seqlens_k=bounds,
            max_seqlen_q=1, max_seqlen_k=1, softmax_scale=qk_dim ** -0.5,
            causal=True, sequence_lengths_q=(1,), sequence_lengths_k=(1,),
        )

    def _warmup_flash_mla(self, flash_mla) -> None:
        """Launch the exact K3 decode kernel once before HTTP readiness."""
        device = torch.device("cuda", torch.cuda.current_device())
        cache_seqlens = torch.ones((1,), dtype=torch.int32, device=device)
        query = torch.zeros(
            (1, 1, 12, 576), dtype=torch.bfloat16, device=device
        )
        blocked_k = torch.zeros(
            (1, 64, 1, 576), dtype=torch.bfloat16, device=device
        )
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        # Warm the same capability-selected kernel the decode forward uses
        # (flash_mla on Hopper, flashinfer trtllm-gen on Blackwell).
        from batchgen.ops.attention.mla.paged_decode import mla_paged_decode

        mla_paged_decode(query, blocked_k, block_table, cache_seqlens, 512, 576 ** -0.5)
        # Compile the dense prefill signature before readiness as well. Packed
        # sequence lengths affect planning, not the native kernel signature.
        from batchgen.ops.attention.varlen_dispatch import varlen_attention_func

        cfg = self.loaded_model_config
        heads = cfg.num_attention_heads
        qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        q = torch.zeros((1, heads, qk_dim), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, heads, cfg.v_head_dim), dtype=torch.bfloat16, device=device)
        bounds = torch.tensor([0, 1], dtype=torch.int32, device=device)
        varlen_attention_func(
            q, q, v, cu_seqlens_q=bounds, cu_seqlens_k=bounds,
            max_seqlen_q=1, max_seqlen_k=1, softmax_scale=qk_dim ** -0.5,
            causal=True, sequence_lengths_q=(1,), sequence_lengths_k=(1,),
        )
        torch.cuda.synchronize(device)

    def _warmup_fp8_primary_kv(self, storage_dtype: str) -> str:
        """Warm FP8 primary KV decode and dense prefill varlen kernels."""
        from .kv_layout import FP8_PRIMARY_KV_DTYPE, MLA_LATENT_DIM

        device = torch.device("cuda", torch.cuda.current_device())
        layout = self.engine_config.Host_Paged_KV_Config
        attention = self.engine_config.Basic_Config.server_layout.decode.attention
        decode_heads = int(self.loaded_model_config.num_attention_heads) // int(
            attention.group_size
        )
        if storage_dtype == FP8_PRIMARY_KV_DTYPE:
            from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL
            from batchgen.ops.attention.mla.trtllm_gen_mla import trtllm_gen_mla_decode

            context_parallel = attention.kv_shard == KV_CONTEXT_PARALLEL
            top_k = int(self.loaded_model_config.dsa().index_topk)
            if context_parallel:
                top_k = (top_k + attention.group_size - 1) // attention.group_size
            query = torch.zeros(
                (1, 1, decode_heads, MLA_LATENT_DIM),
                dtype=torch.float8_e4m3fn, device=device,
            )
            blocked_k = torch.zeros(
                (1, layout.page_size, 1, layout.k_head_dim),
                dtype=torch.float8_e4m3fn, device=device,
            )
            trtllm_gen_mla_decode(
                query, blocked_k,
                torch.zeros((1, 1, top_k), dtype=torch.int32, device=device),
                torch.ones(1, dtype=torch.int32, device=device),
                kv_lora_rank=512, max_seq_len=top_k,
                softmax_scale=MLA_LATENT_DIM ** -0.5, sparse_top_k=top_k,
                return_lse=context_parallel,
            )
            backend = "trtllm_gen_mla"
        else:
            from .primary_kv_decode import decode_packed_primary_kv

            query = torch.zeros(
                (1, 1, decode_heads, MLA_LATENT_DIM),
                dtype=torch.bfloat16, device=device,
            )
            blocked_k = torch.zeros(
                (1, layout.page_size, layout.num_k_heads, layout.k_head_dim),
                dtype=torch.uint8, device=device,
            )
            indices = torch.zeros((1, 1), dtype=torch.int32, device=device)
            lengths = torch.ones((1,), dtype=torch.int32, device=device)
            decode_packed_primary_kv(
                query, blocked_k, indices, indices, lengths, MLA_LATENT_DIM ** -0.5,
            )
            backend = "flash_mla"
        self._warmup_prefill_varlen(device)
        torch.cuda.synchronize(device)
        return backend

    def _preload_family_runtime_extensions(self) -> tuple:
        """Load Kimi-K3's first-forward CUDA extensions before HTTP readiness."""
        from batchgen.ops.moe.dispatch_scatter_3d import _load_dispatch_reduce_module
        from batchgen_kernels.conv1d import _get_ext as _get_causal_conv1d_ext
        try:
            from batchgen_kernels.attention.kda_fused_decode import (
                _get_ext as _get_kda_fused_decode_ext,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Rank {self.rank}: required Kimi-K3 extension "
                f"kda_fused_decode failed to load - {exc}"
            ) from exc

        required_extensions = (
            ("causal_conv1d", _get_causal_conv1d_ext),
            ("dispatch_scatter_3d", _load_dispatch_reduce_module),
            ("kda_fused_decode", _get_kda_fused_decode_ext),
        )
        loaded = []
        for name, loader in required_extensions:
            try:
                ext = loader()
            except Exception as e:
                raise RuntimeError(
                    f"Rank {self.rank}: required Kimi-K3 extension {name} failed to load - {e}"
                ) from e
            if ext is None:
                raise RuntimeError(
                    f"Rank {self.rank}: required Kimi-K3 extension {name} failed to load"
                )
            loaded.append(name)
            logging.info(
                f"Rank {self.rank}: [K3_STARTUP] Loaded runtime extension {name}"
            )

        storage_dtype = getattr(
            getattr(getattr(self, "engine_config", None), "Host_Paged_KV_Config", None),
            "storage_dtype",
            None,
        )
        if storage_dtype in ("float8_e4m3fn", "uint8"):
            backend = self._warmup_fp8_primary_kv(storage_dtype)
            loaded.append(backend)
            logging.info(
                "Rank %s: [K3_STARTUP] Loaded and warmed primary KV backend %s",
                self.rank, backend,
            )
            return tuple(loaded)

        try:
            import flash_mla
        except ImportError as e:
            raise RuntimeError(
                f"Rank {self.rank}: required Kimi-K3 extension flash_mla failed to load - {e}"
            ) from e
        for symbol in ("flash_mla_with_kvcache", "get_mla_metadata"):
            if not callable(getattr(flash_mla, symbol, None)):
                raise RuntimeError(
                    f"Rank {self.rank}: required Kimi-K3 extension flash_mla is "
                    f"missing callable {symbol}"
                )
        self._warmup_flash_mla(flash_mla)
        loaded.append("flash_mla")
        logging.info(
            f"Rank {self.rank}: [K3_STARTUP] Loaded and warmed runtime extension flash_mla"
        )
        return tuple(loaded)

    def preload_runtime_extensions(self) -> tuple:
        """Model-specific native dependencies, resolved before readiness.

        Loads Kimi-K3's family-wide extensions first, then any DSA-specific
        runtime kernels (Kimi-K3.1). Returns the names resolved.
        """
        resolved = list(self._preload_family_runtime_extensions())
        dsa = getattr(self.loaded_model_config, "dsa", None)
        if dsa is None or dsa() is None:
            return tuple(resolved)
        from .dsa_runtime import preload_dsa_runtime

        dsa_resolved = preload_dsa_runtime()
        logging.info(
            "Rank %s: [K3_STARTUP] Loaded DSA runtime %s", self.rank, list(dsa_resolved)
        )
        resolved.extend(dsa_resolved)
        return tuple(resolved)

    def prewarm_deepep_exchange(self) -> bool:
        """Build the process-lifetime DeepEP low-latency buffer at startup.

        The first decode configure otherwise pays the 16-rank NVSHMEM
        handshake (~5 s of the ~19 s first configure, r38) inside the measured
        wall; the exchange only depends on the graph geometry (max group
        bucket / TP, latent width, expert counts), so it can exist before the
        first admission. ~1.9 GiB of HBM for the prefill phase (98 GiB free).
        """
        if not bool(getattr(self.engine_config.Module_Batching_Config, "k3_deepep_ll", False)):
            return False
        import torch.distributed as dist

        from batchgen.ops.moe.deepep_ll import get_low_latency_exchange

        from .moe_cuda_graph_segments import k3_moe_graph_buckets
        if not dist.is_initialized() or dist.get_world_size() != self.world_size:
            raise RuntimeError("k3_deepep_ll: torch.distributed world != EP world")
        basic = self.engine_config.Basic_Config
        buckets = list(getattr(basic, "decode_graph_buckets", None) or [])
        if not buckets:
            from .cuda_graph_segments import DEFAULT_DECODE_GRAPH_BUCKETS
            buckets = list(DEFAULT_DECODE_GRAPH_BUCKETS)
        tp = int(self._attn_tp_size)
        max_lt = max(k3_moe_graph_buckets(buckets, tp)) // tp
        # the routed latent width (the TP-sharded down_proj only holds 1/tp of it)
        latent = int(getattr(self.loaded_model_config, "routed_expert_hidden_size", 0) or 0)
        if latent <= 0:
            raise RuntimeError("k3_deepep_ll: routed_expert_hidden_size missing from the model config")
        t0 = time.perf_counter()
        ex = get_low_latency_exchange(
            dist.group.WORLD, max_tokens_per_rank=max_lt, hidden=latent,
            num_experts=self.num_experts, num_local_experts=self.experts_per_rank)
        logging.info(
            "[K3] DeepEP low-latency exchange prewarmed at startup: max %d tokens/rank, hidden %d, "
            "%d experts, rdma buffer %.0f MiB (%.1fs)",
            ex.max_tokens_per_rank, ex.hidden, ex.num_experts, ex.rdma_bytes / 2**20,
            time.perf_counter() - t0)
        return True

    def decode_step_graph(self):
        """The decode driver's per-step graph policy handle, or ``None``.

        The worker's decode loop (``decode_engine.DecoupledGpuDecode.run``)
        reads this once per decode round and drives each step through
        ``begin_decode_step`` / ``replay_whole_model_step`` /
        ``end_decode_step``. ``None`` (graph mode "off", or before the first
        decode configure) means every step runs the plain eager forward.
        """
        return self._decode_graph

    def prewarm_decode_graphs(self, gpu_manager=None, decode_buckets=None):
        """Capture the decode graph adapter's whole bucket ladder, once.

        GPU KV allocation is intentionally worker-owned and happens after this
        manager's ``configure_decoding`` call.  The worker therefore passes
        the initialized manager here so the graph's MLA capture can bind its
        stable page-table/K-cache addresses without duplicating KV lifecycle
        logic in the PSM.

        The adapter captures its ladder at its first prewarm and only replays
        afterwards (``KimiLinearDecodeGraph.prewarm_decode_graphs``). A kept
        decode instance (``decode_graphs_persist_across_suspend``) reaches
        that first prewarm through the worker's startup decode graph capture,
        before readiness; every later decode configure only verifies the KV
        storage the ladder baked. A rebuilt instance captures its own ladder
        at its decode configure.

        ``decode_buckets`` is ignored: this manager's bucket ladder comes
        from the planner (``Basic_Config.decode_graph_buckets``), and the
        worker passes None here because no whole-model graph flag is in play.
        """
        if self._decode_graph is None:
            return False
        if gpu_manager is not None:
            manager = getattr(gpu_manager, "primary", gpu_manager)
            phase_state.bind_decode_entry(
                AttnWrapperBase,
                gpu_paged_kv_manager=manager,
                # Kimi-K3.1: the DSA spans also bake the auxiliary (index-key)
                # cache; a single-region manager binds none.
                gpu_paged_kv_manager_aux=getattr(
                    gpu_manager, "auxiliary", None
                ),
            )
        captured = self._decode_graph.prewarm_decode_graphs()
        if (
            self.decode_graphs_persist_across_suspend
            and not self._decode_graph.ladder_captured
        ):
            # The worker's startup capture relies on this call to have
            # captured the kept instance's ladder before readiness; returning
            # without it would move the capture after readiness silently.
            raise RuntimeError(
                f"Kimi-K3 rank {self.global_rank}: decode graph prewarm "
                "captured no ladder for a kept decode instance whose graphs "
                "persist across SUSPEND"
            )
        return captured

    def startup_decode_probe_step(self, padding_bsz: int) -> None:
        with self.prepare_startup_decode_probe(padding_bsz) as run_step:
            run_step()

    @contextmanager
    def prepare_startup_decode_probe(self, padding_bsz: int):
        """Prepare a reusable cap-width synthetic decode step for startup accounting.

        The worker owns sequence admission, paged-KV pool pages, and KDA slot
        lifetime for real rows; at this startup seam none of those rows exist
        yet. The probe therefore:

        - allocates ``padding_bsz`` KDA state slots through the REAL
          ``KDAStateGPUManager`` under reserved synthetic sequence ids
          (``_KDA_PROBE_SEQ_ID_BASE`` downward) and releases every one of
          them in ``finally``, so the pool's free count and sequence map end
          exactly as they began (the caller runs this step three times —
          warm + two measured — and the two measured runs must agree);
        - installs a tiny synthetic paged-KV surface for the NoPE-MLA layers
          at the deployment page size (never a guessed one), holding the MLA
          LATENT geometry (``kv_lora_rank + qk_rope_head_dim`` per token, one
          KV head). Physical pages are O(batch): the page-table entry that
          holds each row's write position maps to that row's own page, and
          every history entry maps to one shared read-only zero page (the
          probe writes only the new token, so sharing history pages is
          race-free at any synthetic context length);
        - on the Kimi-K3.1 DSA variant (``module.indexer`` present) also
          installs a synthetic AUXILIARY index-key surface with the same page
          geometry in DeepGEMM's page-split FP8 carrier
          (``index_head_dim`` e4m3 bytes + 4 scale bytes per token, one K
          head) plus the sequence->slot map ``dsa_decode_forward`` resolves,
          and sets every row's context to ``index_topk + 1`` tokens, because
          a row at or under ``index_topk`` runs the dense K3 decode and the
          probe would never execute the sparse selection kernels (the fused
          index-K writer, the page-split top-k scorer and the sparse MLA
          attention all run REAL at cap width). Host-append callbacks stay
          None for both regions, which ``_forward_decode_dsa`` tolerates by
          appending nothing. Honest exclusion: the scorer's context width is
          ``index_topk + 1``, the minimal long context, so transients that
          grow with a longer decode context are not measured here;
        - drives every configured resident-EP MoE layer at a fabricated
          round-robin uniform top-k routing through the real EP collectives
          (symmetric shapes on all ranks), and finishes the step through the
          LM head and ``sample_tokens``.

        Width semantics (per-rank vs attention group): ``padding_bsz`` is the
        PER-RANK decode cap the worker configures
        (``configure_decoding(padding_bsz=...)``). At attention group size
        G == 1 that is simply this rank's row count. At G > 1 a serve group
        replicates every row onto all G of its ranks, so the per-rank cap
        counts the GROUP's rows as seen by this rank's attention: the probe
        allocates ``padding_bsz`` KDA slots and ``padding_bsz`` MLA rows on
        every rank (each rank holds its own head shard of the same rows),
        while the MoE path scatters them into G distinct DP slices of
        ``ceil(padding_bsz / G)`` rows per rank — exactly the
        ``set_num_tokens_per_rank`` layout the worker syncs per step.

        Named refusals (StartupDecodeProbeError): no CUDA; width above the
        configured cap; missing model, EP communicator, or KDA state manager;
        wrong phase; no deployment page size; insufficient free KDA slots;
        streamed (non-resident) decode MoE (K3.1's planner defaults decode to
        resident_ep like K3's, so this names the fallback, not the default);
        and a DSA indexer without positive ``index_topk``/``index_head_dim``
        geometry or with a per-layer ``index_head_dim`` disagreement.
        """
        if not torch.cuda.is_available():
            raise StartupDecodeProbeError(
                "startup decode probe requires CUDA; refusing to measure on CPU"
            )

        configured_cap = getattr(self, "padding_bsz", None)
        if configured_cap is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires configure_decoding() to set a cap"
            )
        plan = plan_startup_decode_probe(padding_bsz, configured_cap)
        plan_bsz = plan.batch_size

        model = self.model
        if model is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires a configured decode model"
            )
        if self.world_size > 1 and self._comm is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires the configured EP communicator"
            )
        if AttnWrapperBase.current_phase_state().phase != "decode":
            raise StartupDecodeProbeError(
                "startup decode probe requires the decode phase to be live"
            )
        if getattr(KimiLinearExpertWrapper, "phase", None) != "decode":
            raise StartupDecodeProbeError(
                "startup decode probe requires the expert wrappers in decode phase"
            )

        layers = list(model.model.layers)
        mla_wrappers = [
            layer.self_attn for layer in layers
            if isinstance(layer.self_attn, KimiLinearAttnWrapper)
        ]
        kda_wrappers = [
            layer.self_attn for layer in layers
            if isinstance(layer.self_attn, KimiLinearKDAWrapper)
        ]
        # Kimi-K3.1 DSA variant: the probe fabricates the auxiliary index-key
        # surface, so it only needs the indexer GEOMETRY here — index_topk to
        # make every synthetic row long (a row at or under index_topk decodes
        # on the dense K3 path and the sparse kernels would never run) and
        # index_head_dim to size the page-split FP8 carrier.
        dsa_modules = [
            wrapper.module for wrapper in mla_wrappers
            if getattr(wrapper.module, "indexer", None) is not None
        ]
        dsa_index_topk = 0
        dsa_index_head_dim = 0
        for dsa_module in dsa_modules:
            indexer = dsa_module.indexer
            topk = int(getattr(indexer, "index_topk", 0) or 0)
            head_dim = int(getattr(indexer, "index_head_dim", 0) or 0)
            if topk <= 0 or head_dim <= 0:
                raise StartupDecodeProbeError(
                    "startup decode probe requires positive DSA indexer "
                    f"geometry, got index_topk={topk}, "
                    f"index_head_dim={head_dim}"
                )
            if dsa_index_head_dim not in (0, head_dim):
                raise StartupDecodeProbeError(
                    "startup decode probe found disagreeing DSA "
                    f"index_head_dim values ({dsa_index_head_dim} vs "
                    f"{head_dim}); one auxiliary carrier cannot serve both"
                )
            dsa_index_topk = max(dsa_index_topk, topk)
            dsa_index_head_dim = head_dim
        moe_blocks = [
            layer.block_sparse_moe for layer in layers
            if getattr(layer, "block_sparse_moe", None) is not None
        ]
        if not moe_blocks:
            raise StartupDecodeProbeError(
                "startup decode probe found no configured decode MoE layers"
            )
        for moe in moe_blocks:
            if getattr(moe, "_resident_ep_moe", None) is None:
                raise StartupDecodeProbeError(
                    "startup decode probe supports resident-EP decode MoE "
                    "only; a streamed decode MoE layer has no resident shard "
                    "to probe without the worker's H2D streamer"
                )

        state_manager = KimiLinearKDAWrapper.state_manager
        slot_manager = KimiLinearKDAWrapper.slot_manager
        if kda_wrappers and (state_manager is None or slot_manager is None):
            raise StartupDecodeProbeError(
                "startup decode probe requires initialized KDA state pools"
            )

        device = self.engine_config.Basic_Config.device_torch
        try:
            hidden_dtype = next(model.parameters()).dtype
        except StopIteration as exc:
            raise StartupDecodeProbeError(
                "startup decode probe requires model parameters"
            ) from exc

        # MLA latent geometry comes from the live attention module: the paged
        # cache stores one 1-head latent token of kv_lora_rank + qk_rope_head_dim
        # (what update_layer_decode_new_token receives and what
        # get_layer_kv_with_page_table must hand back to mla_paged_decode).
        latent_dim = 0
        if mla_wrappers:
            sample_mla = mla_wrappers[0].module
            latent_dim = int(getattr(sample_mla, "kv_lora_rank", 0)) + int(
                getattr(sample_mla, "qk_rope_head_dim", 0)
            )
            if latent_dim <= 0:
                raise StartupDecodeProbeError(
                    "startup decode probe requires positive MLA latent geometry"
                )
        layout = getattr(self.engine_config, "Host_Paged_KV_Config", None)
        storage_dtype = getattr(layout, "storage_dtype", None)
        primary_dtype = hidden_dtype
        if storage_dtype is not None:
            latent_dim = layout.k_head_dim
            primary_dtype = getattr(torch, storage_dtype)

        synthetic_sids = [_KDA_PROBE_SEQ_ID_BASE - i for i in range(plan_bsz)]
        if kda_wrappers:
            stats = state_manager.get_stats()
            if stats.num_free_state_items < plan_bsz:
                raise StartupDecodeProbeError(
                    "startup decode probe needs "
                    f"{plan_bsz} free KDA state slots, only "
                    f"{stats.num_free_state_items} are free"
                )
            for sid in synthetic_sids:
                if state_manager.has_sequence_state_item(sid):
                    raise StartupDecodeProbeError(
                        f"startup decode probe synthetic sequence id {sid} "
                        "already holds a KDA state slot"
                    )

        ps = AttnWrapperBase.current_phase_state()
        saved_attention_state = {
            name: getattr(ps, name)
            for name in (
                "gpu_paged_kv_manager",
                "gpu_paged_kv_manager_aux",
                "cache_seqlens",
                "max_seqlen",
                "cur_batch",
                "position_ids",
                "attention_mask",
                "kv_append_callback",
                "kv_append_callback_aux",
                "batchgen_debug",
            )
        }
        saved_kda_step_state = [
            (pool, pool.cur_batch_ids, pool.has_initial_state,
             pool.cur_decode_slots, getattr(pool, "cur_decode_slots_plus1", None))
            for pool in KimiLinearKDAWrapper.layer_pools.values()
        ]
        decode_graph = self._decode_graph
        saved_graph_mode = decode_graph.mode if decode_graph is not None else None

        from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )
        saved_ntp = (
            ResidentEPMoELayer.num_tokens_per_rank,
            ResidentEPMXFP4MoELayer.num_tokens_per_rank,
        )
        patched_gates = []
        allocated_sids = []

        num_layers = len(layers)

        # The decode kernels support only the deployment page size; at this
        # startup seam the worker's manager may not be installed on the
        # wrapper, so the page size comes from the ENGINE CONFIG, with the
        # live manager honored when present. The real DSA deployment asserts
        # equal primary/aux page sizes (DualKVCacheCoordinator), so one value
        # serves both synthetic regions.
        source_config = getattr(
            saved_attention_state["gpu_paged_kv_manager"], "config", None
        )
        page_size = int(
            getattr(source_config, "page_size_tokens", 0)
            or getattr(
                getattr(self.engine_config, "Device_Paged_KV_Config", None),
                "page_size",
                0,
            )
            or 0
        )
        if page_size <= 0 and mla_wrappers:
            raise StartupDecodeProbeError(
                "startup decode probe found no deployment page size"
            )

        # Synthetic decode context. Dense K3 keeps the plan's single past
        # token. The K3.1 DSA step routes any row with
        # cache_seqlen <= index_topk to the dense path, so the probe makes
        # every row MINIMALLY LONG (index_topk + 1 tokens): the fused index-K
        # writer, the page-split top-k scorer and the sparse MLA attention
        # all execute with their real cap-width shapes.
        probe_past = dsa_index_topk if dsa_modules else plan.past_tokens
        if page_size > 0:
            pages_per_row = (probe_past + 1 + page_size - 1) // page_size
            write_entry = probe_past // page_size
        else:
            # No MLA layers: no paged surface is built (refused above
            # otherwise), so no page geometry exists either.
            pages_per_row = 0
            write_entry = 0

        def _aliased_page_table() -> torch.Tensor:
            """[plan_bsz, pages_per_row] int32 over plan_bsz + 1 real pages.

            The entry holding the write position maps to that row's own page
            (1 + row); every history entry maps to the shared read-only zero
            page 0. The probe writes only the new token, so sharing history
            pages is race-free, and the synthetic caches stay O(batch) pages
            at any synthetic context length (the DSA arm's index_topk + 1
            context would otherwise need O(batch * index_topk) real tokens).
            """
            table = torch.zeros(
                plan_bsz, pages_per_row, dtype=torch.int32, device=device
            )
            table[:, write_entry] = torch.arange(
                1, plan_bsz + 1, dtype=torch.int32, device=device
            )
            return table

        class _SyntheticPagedKV:
            """Minimal paged-KV surface for the Kimi NoPE-MLA decode.

            ``mla_decoding_nope_with_pagekv`` consumes exactly ``.device``,
            ``update_layer_decode_new_token(...)`` and
            ``get_layer_kv_with_page_table(layer_idx=...)``; the K3.1 sparse
            step (``dsa_decode_forward``) additionally reads
            ``.config.page_size_tokens``. MLA stores no V, so no V cache is
            allocated and None is returned in its place.
            """

            def __init__(self):
                self.device = device
                self.page_size = page_size
                self.config = types.SimpleNamespace(
                    page_size_tokens=page_size, kv_dtype=primary_dtype,
                )
                self.page_table = _aliased_page_table()
                # One latent head per token: [L, pages, page_size, 1, latent].
                self.k_cache = torch.zeros(
                    (num_layers, plan_bsz + 1, page_size, 1, latent_dim),
                    dtype=primary_dtype,
                    device=device,
                )

            def update_layer_decode_new_token(
                self,
                *,
                k_tensor,
                v_tensor,
                sequence_lengths,
                layer_idx,
                batch_slice=None,
                **_kwargs,
            ):
                if batch_slice is not None:
                    start, end = batch_slice
                    rows = slice(start, end)
                    lengths = sequence_lengths[start:end]
                else:
                    rows = slice(None)
                    lengths = sequence_lengths
                lengths = lengths.to(dtype=torch.long)
                page_indices = lengths // self.page_size
                offsets = lengths % self.page_size
                pages = self.page_table[rows].gather(
                    1, page_indices[:, None]
                ).squeeze(1)
                self.k_cache[layer_idx, pages, offsets] = k_tensor[:, 0].to(
                    self.k_cache.dtype
                )
                if v_tensor is not None:
                    raise StartupDecodeProbeError(
                        "startup decode probe synthetic KV holds the MLA "
                        "latent only; no V cache exists to write"
                    )

            def get_layer_kv_with_page_table(self, layer_idx):
                return self.k_cache[layer_idx], None, self.page_table

            def decode_write_targets(self, positions, slot_indices):
                """The manager contract the decode writers read. The probe's
                aliased pages hold every row's token on this rank, as a
                replicated store does, so the targets are the inputs."""
                return positions, slot_indices

        class _SyntheticPagedKVAux:
            """Minimal AUXILIARY (index-key) surface for the K3.1 DSA decode.

            ``dsa_decode_forward`` consumes exactly ``.device``,
            ``.config.page_size_tokens``,
            ``._gpu_page_table_manager.seq_id_to_slot`` (the aux slot
            indirection ``batch_slot_indices`` resolves) and
            ``get_layer_kv_with_page_table(layer_idx)``. The cache is
            DeepGEMM's page-split FP8 carrier the real aux manager allocates
            (``cache_is_page_split``): per token, ``index_head_dim`` e4m3 key
            bytes plus one fp32 scale, as BYTES of a 1-byte-element tensor
            ``[pages, page_size, 1, index_head_dim + SCALE_BYTES_PER_TOKEN]``.
            Zero bytes decode to all-zero keys and scales — finite, so the
            ReLU-gated scorer and the sparse attention stay NaN-free.
            """

            def __init__(self):
                self.device = device
                self.config = types.SimpleNamespace(
                    page_size_tokens=page_size
                )
                self.page_table = _aliased_page_table()
                self.k_cache = torch.zeros(
                    (
                        num_layers,
                        plan_bsz + 1,
                        page_size,
                        1,
                        dsa_index_head_dim + _DSA_PAGE_SPLIT_SCALE_BYTES,
                    ),
                    dtype=torch.uint8,
                    device=device,
                )
                self._gpu_page_table_manager = types.SimpleNamespace(
                    seq_id_to_slot={
                        sid: row for row, sid in enumerate(synthetic_sids)
                    }
                )

            def get_layer_kv_with_page_table(self, layer_idx):
                return self.k_cache[layer_idx], None, self.page_table

            def decode_write_targets(self, positions, slot_indices):
                """As the latent surface: every row's index key is stored on
                this rank, so the write targets are the inputs."""
                return positions, slot_indices

        try:
            # Force the eager decode path for the probe: the graph adapter's
            # replays bind the worker's real page tables and slot buffers,
            # which this synthetic step must not touch. The configured mode
            # (and any batchgen_debug override) is restored below.
            if decode_graph is not None:
                decode_graph.set_mode("eager")
            phase_state.bind_debug(AttnWrapperBase, batchgen_debug=None)

            phase_state.bind_decode_entry(
                AttnWrapperBase,
                gpu_paged_kv_manager=(
                    _SyntheticPagedKV() if mla_wrappers else None
                ),
                gpu_paged_kv_manager_aux=(
                    _SyntheticPagedKVAux() if dsa_modules else None
                ),
            )
            phase_state.bind_step(
                AttnWrapperBase,
                cache_seqlens=torch.full(
                    (plan_bsz,), probe_past + 1,
                    dtype=torch.int32,
                    device=device,
                ),
                max_seqlen=probe_past + 1,
                cur_batch=list(synthetic_sids),
                position_ids=torch.full(
                    (plan_bsz, 1), probe_past,
                    dtype=torch.long,
                    device=device,
                ),
                attention_mask=None,
            )
            # Both Host-append callbacks stay None for the probe;
            # _forward_decode_dsa appends nothing in that case (it requires
            # the aux callback only when the latent one is bound).
            phase_state.bind_kv_append(
                AttnWrapperBase,
                kv_append_callback=None,
                kv_append_callback_aux=None,
            )

            if kda_wrappers:
                for sid in synthetic_sids:
                    slot_manager.alloc(sid)
                    allocated_sids.append(sid)

            # The worker syncs this scalar before every decode step; the
            # probe is its own symmetric step at the cap, so every rank sets
            # the same post-scatter DP share.
            G = max(1, int(self._attn_tp_size))
            self.set_num_tokens_per_rank(-(-plan_bsz // G))

            # Make the routed workload uniform without changing any gate
            # parameter or retaining a probe-only module attribute.
            for moe in moe_blocks:
                gate = moe.gate
                num_experts = int(gate.num_experts)
                top_k = int(gate.top_k)
                original = gate.__dict__.get("forward", None)

                def _uniform_gate_forward(
                    hidden_states,
                    *,
                    _num_experts=num_experts,
                    _top_k=top_k,
                ):
                    rows = hidden_states.reshape(
                        -1, hidden_states.shape[-1]
                    ).shape[0]
                    topk_idx = uniform_expert_assignment(
                        rows,
                        _num_experts,
                        _top_k,
                        device=hidden_states.device,
                    )
                    topk_weight = torch.full(
                        (rows, _top_k),
                        1.0 / _top_k,
                        dtype=torch.float32,
                        device=hidden_states.device,
                    )
                    return topk_idx, topk_weight

                gate.__dict__["forward"] = _uniform_gate_forward
                patched_gates.append((gate, original))

            input_ids = torch.zeros(
                (plan_bsz, 1), dtype=torch.long, device=device
            )
            position_ids = torch.full(
                (plan_bsz, 1), probe_past,
                dtype=torch.long,
                device=device,
            )
            from batchgen.ops.sampling import sample_tokens

            @torch.inference_mode()
            def run_step():
                outputs = model(input_ids=input_ids, position_ids=position_ids)
                logits = outputs.logits[:, -1, :]
                sampled_tokens = sample_tokens(logits, temperature=1.0, top_p=1.0, top_k=0)
                del sampled_tokens, logits, outputs

            yield run_step
        finally:
            input_ids = position_ids = None
            for gate, original in reversed(patched_gates):
                if original is None:
                    gate.__dict__.pop("forward", None)
                else:
                    gate.__dict__["forward"] = original
            (
                ResidentEPMoELayer.num_tokens_per_rank,
                ResidentEPMXFP4MoELayer.num_tokens_per_rank,
            ) = saved_ntp
            if allocated_sids and state_manager is not None:
                state_manager.release_sequence_states(allocated_sids)
            for pool, cur_ids, has_init, cur_slots, shifted in saved_kda_step_state:
                pool.cur_batch_ids = cur_ids
                pool.has_initial_state = has_init
                pool.cur_decode_slots = cur_slots
                if hasattr(pool, "cur_decode_slots_plus1") or shifted is not None:
                    pool.cur_decode_slots_plus1 = shifted
            if decode_graph is not None and saved_graph_mode is not None:
                decode_graph.set_mode(saved_graph_mode)
            phase_state.restore_saved_state(AttnWrapperBase, saved_attention_state)

    def _resident_moe_tp_group(self, moe_layout):
        """Process group whose rank order is the resident TP MoE slice order.

        The TP layout slices every expert over (global rank, world size)
        (``_resident_tp_slice``), so the group spans the world: the attention
        TP group when it does (single-group decode), else the default world
        group. ``None`` (EP layout, one rank, no process group) keeps the
        direct per-rank window copies.
        """
        import torch.distributed as dist

        if moe_layout != "tp" or self.world_size <= 1 or not dist.is_initialized():
            return None
        if self.world_size == self._attn_tp_size and self._attn_tp_group is not None:
            return self._attn_tp_group
        return dist.group.WORLD

    def _make_resident_ep_arena(self, nbytes):
        """Reserve one fixed-address virtual range for the resident EP shard.

        Split out so the lifecycle can be exercised without a device: CUDA
        VMM is the only production implementation.
        """
        from batchgen.cuda_graph.vmm_arena import VmmArena

        # The arena rounds only to the allocation granularity (exact tail
        # chunk), so larger chunks cost zero extra HBM while reducing driver
        # create/map/release calls on every map/unmap cycle.
        return VmmArena(
            self.engine_config.Basic_Config.device_torch,
            nbytes,
            chunk_bytes=8 << 30,
        )

    def _resident_ep_arena_bytes(self, mxfp4, *, decode_impl="marlin", moe_layout="ep"):
        """Bytes the whole resident EP shard takes in the arena."""
        if mxfp4:
            from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
                resident_ep_mxfp4_arena_bytes,
            )

            return resident_ep_mxfp4_arena_bytes(
                self.model.model.layers,
                self.core_engine.get_tensor,
                self.local_expert_start,
                self.experts_per_rank,
                decode_impl=decode_impl, moe_layout=moe_layout,
                rank=self.global_rank, world_size=self.world_size,
            )
        from batchgen.ops.moe.fused_moe_bf16_resident import resident_ep_arena_bytes

        return resident_ep_arena_bytes(
            self.model.model.layers,
            self.experts_per_rank,
            self.loaded_model_config.moe_intermediate_size,
        )

    def _activate_resident_moe(self, mode):
        """Switch resident partitions without losing graph-bound decode rows."""
        if self._resident_mode is not None and self._resident_mode != mode:
            if self._resident_ep_built:
                self._release_resident_ep_decode()
            attached = [(moe, moe._resident_ep_moe) for moe in self._resident_ep_moes]
            self._parked_resident[self._resident_mode] = (
                self._resident_ep_arena, self._resident_ep_shards, attached,
            )
            for moe, _ in attached:
                moe._resident_ep_moe = None
            self._resident_ep_arena, self._resident_ep_shards, restored = (
                self._parked_resident.pop(mode, (None, {}, []))
            )
            self._resident_ep_moes = [moe for moe, _ in restored]
            for moe, resident in restored:
                moe._resident_ep_moe = resident
        self._resident_mode = mode
        kept = self._resident_ep_built
        self._init_resident_ep_decode(moe_mode=mode)
        logging.info(
            "[K3_MOE] %s arena %s", mode,
            "kept isomorphic (0 B moved)" if kept else "refilled from host",
        )

    def _init_resident_ep_decode(self, *, moe_mode=None):
        """Make the resident EP shard live on the model (idempotent) and attach
        a resident layer to every MoE block.

        The shard lives in a process-lifetime fixed-address arena. The first
        build creates the arena and carves the resolved backend's weight and
        scale shapes, then binds pointer tables or the native weight pack;
        every later build (after a decode SUSPEND or RETIRE) maps the arena
        again and refills the same rows in place, so the pointer tables and
        every captured decode graph keep valid addresses. Blocks that still
        carry their resident layer (a kept decode instance) keep it; a
        rebuilt model gets new resident layers over the recorded rows.

        Source is the host copy-engine weight storage (core_engine.get_tensor,
        the exact tensors the streamed path consumes) — after this H2D there
        is no per-step expert traffic in decode. HBM arithmetic for the
        ~84 GiB/rank K3 world16 shards lives at the allocation site
        (batchgen.ops.moe.fused_moe_bf16_resident.build_layer_shard).
        """
        if self._resident_ep_built:
            self._assert_resident_ep_attached()
            return
        assert self.world_size == 1 or self._comm is not None, (
            "resident-EP decode needs the NCCL communicator (worker passes "
            "it via configure_decoding(comm=...) or set_comm); world_size 1 "
            "runs without collectives and needs none"
        )
        cfg = self.loaded_model_config
        device = self.engine_config.Basic_Config.device_torch
        from .k3.mxfp4_expert import is_mxfp4_quantized

        mxfp4 = is_mxfp4_quantized(cfg)
        shard_options = {}
        if mxfp4:
            from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
                normalize_moe_decode_impl,
            )

            decode_impl = normalize_moe_decode_impl(getattr(
                self.engine_config.Module_Batching_Config,
                "k3_moe_decode_impl", "marlin",
            ))
            # Resolve before allocation: sizing and build use the same backend
            # and the planner's phase layout (K3, K5), including TP slicing.
            # Both schemes produce partials over the same global latent rows
            # for the combine, including with TP-sharded latent projections.
            if (decode_impl == "marlin" and torch.cuda.is_available()
                    and torch.cuda.get_device_capability(device)[0] == 10):
                raise RuntimeError("Blackwell resident MXFP4 requires native FP4, not Marlin")
            moe_layout = "tp" if (moe_mode or self._decode_moe_mode()) == "resident_tp" else "ep"
            shard_options = dict(decode_impl=decode_impl, moe_layout=moe_layout)
        if self._resident_ep_arena is None:
            self._resident_ep_arena = self._make_resident_ep_arena(
                self._resident_ep_arena_bytes(mxfp4, **shard_options)
            )
        elif self._resident_ep_arena.is_mapped:
            raise RuntimeError(
                f"Kimi-K3 rank {self.global_rank}: resident EP build found the "
                "arena still mapped while the shard is marked released"
            )
        # The prefill phase's cached blocks go back to the driver first: the
        # arena maps physical memory outside the caching allocator.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._resident_ep_arena.map()

        if mxfp4:
            # Both MXFP4 layouts occupy the same manager-owned arena lifecycle.
            # The resident layer runs the latent dataflow (down/norm/up seam).
            from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
                build_resident_ep_mxfp4_layers,
            )

            build_resident_ep_mxfp4_layers(
                self.model.model.layers,
                self.core_engine.get_tensor,
                self._comm,
                self.world_size,
                self.global_rank,
                self.local_expert_start,
                self.experts_per_rank,
                device,
                shards=self._resident_ep_shards,
                arena=self._resident_ep_arena,
                tp_group=self._resident_moe_tp_group(shard_options["moe_layout"]),
                **shard_options,
            )
            if self._latent_projections_sharded():
                from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
                    DecodeTPCommunicator,
                )

                combine_comm = self._decode_tp_comm
                if combine_comm is None:
                    # All expert ranks contribute to every row. A single TP
                    # group covers them all in single-group decode; otherwise
                    # the default world group covers the full expert layout.
                    group = (
                        self._attn_tp_group
                        if self.world_size == self._attn_tp_size
                        else None
                    )
                    combine_comm = DecodeTPCommunicator(group, device)
                for layer in self.model.model.layers:
                    moe = getattr(layer, "block_sparse_moe", None)
                    resident = getattr(moe, "_resident_ep_moe", None) if moe is not None else None
                    if resident is not None:
                        resident.set_latent_tp(
                            self._attn_tp_size, self._attn_tp_rank, combine_comm
                        )
                        if (
                            self._decode_tp_comm is not None
                            and self._decode_tp_comm.supports_moe_dispatch_gather
                        ):
                            resident.set_decode_dispatch_comm(
                                self._decode_tp_comm
                            )
        else:
            from batchgen.ops.moe.fused_moe_bf16_resident import (
                build_resident_ep_layers,
            )

            build_resident_ep_layers(
                self.model.model.layers,
                self.core_engine.get_tensor,
                self._comm,
                self.world_size,
                self.global_rank,
                self.local_expert_start,
                self.experts_per_rank,
                cfg.moe_intermediate_size,
                device,
                shards=self._resident_ep_shards,
                arena=self._resident_ep_arena,
            )
        self._resident_ep_moes = [
            moe
            for layer in self.model.model.layers
            if (moe := getattr(layer, "block_sparse_moe", None)) is not None
            and getattr(moe, "_resident_ep_moe", None) is not None
        ]
        self._resident_ep_built = True

    def _install_routed_expert_copy_plan(self):
        """Tell the copy engine which bytes of each host expert land in this
        rank's tensor-parallel ring slot.

        The host store holds whole experts in the shuffled EP layout; this
        rank's slice of each is one in-order byte window per kernel operand
        (traced from the shuffle itself, ``_rank_windows``): gate/up weights
        and scales one contiguous run inside the up (w3) or gate (w1)
        container, the down weight and its scales one pitched window. The same
        plan serves every routed expert of every layer (one geometry).
        """
        from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
            MXFP4_GROUP_SIZE,
            MXFP4_PACK_FACTOR,
        )
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import _rank_windows

        cfg = self.loaded_model_config
        N = int(cfg.moe_intermediate_size)
        K = int(cfg.routed_expert_hidden_size)
        windows = _rank_windows(
            N, K, self._streamed_expert_group_rank,
            self._streamed_expert_group_size,
            self.engine_config.Basic_Config.device_torch,
        )

        def split_up_gate(window, part_bytes, packed):
            # The gate/up operand's byte space is the up (w3) container then
            # the gate (w1) container; a rank's run lies inside one of them.
            suffix = ".weight_packed" if packed else ".weight_scale"
            if window.rows != 1:
                raise RuntimeError(f"gate/up window {window} is not one run")
            first = window.base < part_bytes
            base = window.base if first else window.base - part_bytes
            if base + window.row_len > part_bytes:
                raise RuntimeError(
                    f"gate/up window {window} straddles the up and gate "
                    "containers")
            return ("w3" if first else "w1") + suffix, base

        w1_packed_bytes = N * (K // MXFP4_PACK_FACTOR)
        w1_scale_bytes = N * (K // MXFP4_GROUP_SIZE)
        entries = []
        for dst, window, src in (
            ("gemm1.packed", windows["g1_packed"],
             split_up_gate(windows["g1_packed"], w1_packed_bytes, True)),
            ("gemm1.scale", windows["g1_scale"],
             split_up_gate(windows["g1_scale"], w1_scale_bytes, False)),
            ("gemm2.packed", windows["g2_packed"], ("w2.weight_packed", windows["g2_packed"].base)),
            ("gemm2.scale", windows["g2_scale"], ("w2.weight_scale", windows["g2_scale"].base)),
        ):
            src_name, base = src
            entries.append((dst, src_name, int(base), int(window.rows),
                            int(window.stride), int(window.row_len)))
        self.core_engine.set_module_copy_plan("routed_expert", entries)
        logging.info(
            "[K3_PREFILL_MOE] rank %d: routed-expert copy plan %s",
            self.global_rank, entries)

    @property
    def _prefill_grouped_chunk_rows(self):
        """DP8 uses the planned node-wide stripe width (up to 131K when budgeted).
        TP prefill uses the planned node-wide chunk."""
        batching = self.engine_config.Module_Batching_Config
        configured = int(getattr(batching, "k3_prefill_grouped_chunk_rows", 0) or 0)
        if getattr(self, "_dp8_prefill", False):
            cap = int(getattr(batching, "prefill_micro_batch_token_cap", 0) or 0)
            return max(configured, cap)
        return configured

    def _init_streamed_sp8_prefill(self):
        """Attach one reusable layer-wise all-expert buffer to every K3 MoE."""
        if self._streamed_sp8_buffer is not None:
            return
        cfg = self.loaded_model_config
        from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import (
            StreamedSP8LayerBuffer,
            StreamedSP8MXFP4MoELayer,
        )

        expert_ring_depth = int(
            self.engine_config.GPU_Buffer_Config
            .num_prefill_module_buffer["routed_expert"]
        )
        if expert_ring_depth <= 0:
            raise RuntimeError(
                "streamed-SP8 prefill requires a positive routed-expert "
                "prefill ring depth"
            )
        # Both bounds come from the planner (the machine profile row on TP8);
        # a missing value is a planning error, never a default.
        batching = self.engine_config.Module_Batching_Config
        planned_rows = {
            "k3_prefill_grouped_chunk_rows": self._prefill_grouped_chunk_rows,
            "k3_prefill_collective_stripe_threshold_rows": int(
                getattr(batching, "k3_prefill_collective_stripe_threshold_rows", 0) or 0
            ),
        }
        for name, rows in planned_rows.items():
            if rows <= 0:
                raise RuntimeError(
                    f"streamed-SP8 prefill requires a planned positive "
                    f"Module_Batching_Config.{name}; the planner did not set it"
                )
        scheme = self._prefill_moe_scheme()
        if scheme == "tp":
            self._install_routed_expert_copy_plan()
        self._streamed_sp8_buffer = StreamedSP8LayerBuffer(
            scheme=scheme,
            core_engine=self.core_engine,
            device=self.engine_config.Basic_Config.device_torch,
            tp_group=self._weight_tp_group,
            tp_rank=self._streamed_expert_group_rank,
            tp_size=self._streamed_expert_group_size,
            num_experts=cfg.n_routed_experts,
            intermediate_size=cfg.moe_intermediate_size,
            latent_size=cfg.routed_expert_hidden_size,
            acquire_batch_size=expert_ring_depth,
            layer_indices=[
                layer_idx
                for layer_idx, layer in enumerate(self.model.model.layers)
                if getattr(layer, "block_sparse_moe", None) is not None
                and getattr(layer.block_sparse_moe, "experts", None) is not None
            ],
            # The SERVING store state, not the disk layout: with a native-FP4
            # decode impl the startup pass (shuffle_expert_store_if_needed)
            # rewrites the host store in place into trtllm-gen shuffled bytes,
            # so the ring slots the prefill streams carry those bytes and the
            # prefill must run the same fused FP4 path; only a marlin decode
            # impl leaves marlin words in the store. Same predicate as the
            # shuffle pass, so the two can never disagree.
            expert_weight_layout=(
                "shuffled"
                if self._expert_store_is_shuffled()
                else "marlin"
            ),
            moe_top_k=int(getattr(cfg, "num_experts_per_tok", 0) or 0),
            # The fused prefill runner's AutoTuner ceiling: the grouped path
            # feeds at most chunk_rows rows per call and the striped path at
            # most tp_size*stripe_rows <= chunk_rows, so the planned grouped
            # chunk bound covers both.
            moe_tune_max_tokens=planned_rows["k3_prefill_grouped_chunk_rows"],
        )
        row_group = None if self._dp8_prefill else (
            self._attn_tp_size,
            self._attn_tp_rank,
            self._attn_tp_group,
        )
        order_wait = (
            self._streamed_sp8_buffer.order_tp_collective_after_cross_launch
        )
        for layer_idx, layer in enumerate(self.model.model.layers):
            moe = getattr(layer, "block_sparse_moe", None)
            streamed_moe = (
                moe is not None and getattr(moe, "experts", None) is not None
            )
            dense = getattr(layer, "mlp", None)
            if dense is not None and getattr(dense, "_tp_size", 1) <= 1:
                dense._streamed_sp8_row_group = row_group
                dense._streamed_sp8_profiler = StreamedSP8MXFP4MoELayer
            for norm, profile_name in (
                (
                    getattr(layer, "self_attention_res_norm", None),
                    "self_depth_mix",
                ),
                (getattr(layer, "mlp_res_norm", None), "mlp_depth_mix"),
            ):
                if norm is None:
                    continue
                norm._streamed_sp8_row_group = row_group
                norm._streamed_sp8_order_wait = order_wait
                norm._streamed_sp8_profiler = StreamedSP8MXFP4MoELayer
                norm._streamed_sp8_profile_name = profile_name
                norm._streamed_sp8_layer_idx = layer_idx
                if profile_name == "mlp_depth_mix" and streamed_moe:
                    norm._streamed_sp8_keep_sharded = not self._dp8_prefill
            if not streamed_moe:
                continue
            moe._streamed_sp8_sharded_carry = not self._dp8_prefill
            moe._streamed_sp8_moe = StreamedSP8MXFP4MoELayer(
                layer_idx=layer_idx,
                buffer=self._streamed_sp8_buffer,
                down_proj=(
                    self._streamed_full_latent_projection(layer_idx, "routed_expert_down_proj")
                    if not self._dp8_prefill and self._latent_projections_sharded()
                    else moe.routed_expert_down_proj
                ),
                norm=(
                    moe.routed_expert_norm
                    if getattr(moe, "latent_moe_use_norm", False)
                    else None
                ),
                up_proj=(
                    self._streamed_full_latent_projection(layer_idx, "routed_expert_up_proj")
                    if not self._dp8_prefill and self._latent_projections_sharded()
                    else moe.routed_expert_up_proj
                ),
                chunk_rows=planned_rows["k3_prefill_grouped_chunk_rows"],
                collective_stripe_threshold_rows=planned_rows[
                    "k3_prefill_collective_stripe_threshold_rows"
                ],
            )
            shared = getattr(moe, "shared_experts", None)
            if shared is not None:
                shared._streamed_sp8_profiler = StreamedSP8MXFP4MoELayer
        output_norm = getattr(
            self.model.model, "output_attn_res_norm", None
        )
        if output_norm is not None:
            output_norm._streamed_sp8_row_group = row_group
            output_norm._streamed_sp8_order_wait = order_wait
            output_norm._streamed_sp8_profiler = StreamedSP8MXFP4MoELayer
            output_norm._streamed_sp8_profile_name = "output_depth_mix"
            output_norm._streamed_sp8_keep_sharded = not self._dp8_prefill
        # The cross-node broadcast gate opens at the end of each MoE serving
        # branch; whichever TP8 collective follows first (a depth-mix gather
        # or the next attention all-reduce) must observe every cross-node call
        # already host-enqueued.
        for module in self._streamed_sp8_attention_modules():
            module._streamed_sp8_order_wait = order_wait
            module._streamed_sp8_profiler = StreamedSP8MXFP4MoELayer
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is None or getattr(moe, "experts", None) is None:
                continue
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                attn = getattr(attn, "module", attn)
                attn._streamed_sp8_output_row_shard = not self._dp8_prefill

    def set_num_tokens_per_rank(self, num_tokens_per_rank):
        """Worker hook (duck-typed by _sync_decode_moe_rank_counts): per-step
        MAX decode rows across ranks. Defines the padded all_gather /
        all_reduce layout of the resident-EP decode MoE — every rank
        (including empty ones) sizes the global buffer from this scalar.

        M2b: under TP-G decode the worker passes the POST-scatter share
        ceil(B_grp/G) (each rank owns 1/G of the group's rows after
        moe_forward_resident_ep_decode's scatter), so this scalar stays the
        per-rank distinct-row count the DP-32 resident layer expects."""
        # Drive BOTH resident classes' per-rank layout scalar. Only one is
        # ever materialized per model (BF16 stacked hidden shard vs MXFP4
        # latent shard), but num_tokens_per_rank is a class attribute so
        # setting the unused one is a harmless no-op — and the MXFP4 EP
        # forward (_forward_ep) asserts it before the collectives.
        from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )

        ResidentEPMoELayer.set_num_tokens_per_rank(num_tokens_per_rank)
        ResidentEPMXFP4MoELayer.set_num_tokens_per_rank(num_tokens_per_rank)

    def set_rank_token_counts(self, rank_token_counts):
        """Publish whether every global decode rank has a live row.

        The K3 resident-MXFP4 MoE CUDA graph contains global EP collectives. Its
        graph/eager decision must therefore be identical on all ranks; the
        worker already has the synchronized count vector at the batch boundary,
        so pass it to the resident layer once instead of probing it from every
        forward.
        """
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )
        ResidentEPMXFP4MoELayer.set_rank_token_counts(rank_token_counts)

    def set_rank_token_counts_host(self, rank_token_counts_host):
        """Forward host-side synchronized rank token counts to resident MXFP4 MoE."""
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )
        ResidentEPMXFP4MoELayer.set_rank_token_counts(rank_token_counts_host)

    @property
    def attn_tp_size(self):
        """G — the head-parallel (TP-KDA) sub-group size. 1 == pure DP-32. The
        worker reads this (getattr, default 1) to size the decode MoE padding
        and to gate the decode DP-group assignment / KDA reshard (M2b)."""
        return self._attn_tp_size

    @property
    def attn_tp_group(self):
        """This rank's attention (serve) TP process group; None for G == 1.

        The worker reduces its prefill prefix-pool budget and checks its plan
        digest over this group, so every rank of a serve group runs the same
        wave."""
        return self._attn_tp_group

    def supports_group_pool_prefill(self):
        """Whether the prefill prefix pool stays group-identical at G > 1.

        A serve group replicates every sequence onto all G of its ranks and
        prefills them in lockstep, so one plan per group suffices: each rank
        pools its own head shard of the same segments and the per-layer
        collectives still pair up chunk for chunk. True for the whole family:
        the 48B at G > 1 runs the same resident head-parallel KDA (M2b) and the
        same NoPE-MLA pool seams, and at G == 1 the worker never asks."""
        return True

    def parallel_declaration(self, decode_graph_state=None):
        """Kimi-Linear's parallel layout (batchgen.contracts.parallel_declaration).

        The layout of the facts this manager was built with, through the
        planner's one mapping (``planner.kimi_linear_layout``): the attention
        group size, whether all modules stream in prefill, and the two MoE
        modes. The planner resolves the same layout from the config before
        this manager exists; the worker refuses a start whose built manager
        declares another one.
        """
        from batchgen.models.moonshotai.kimi_linear.planner import (
            kimi_linear_layout,
        )
        from batchgen.contracts.parallel_declaration import (
            GRAPH_MODE_COMPARE,
            GRAPH_MODE_GRAPH,
            DecodeGraphDeclaration,
        )

        graph = getattr(self, "_decode_graph", None)
        graph_mode = getattr(graph, "mode", "eager")
        if graph_mode in (GRAPH_MODE_GRAPH, GRAPH_MODE_COMPARE):
            bucketing = getattr(graph, "bucketing", None)
            buckets = None if bucketing is None else tuple(
                int(bucket) for bucket in bucketing.bucket_sizes
            )
            decode_graph = DecodeGraphDeclaration(graph_mode, buckets)
        else:
            decode_graph = DecodeGraphDeclaration.off()

        return kimi_linear_layout(
            world_size=self.world_size,
            attention_group_size=self._attn_tp_size,
            stream_all_modules=self._stream_all_modules,
            prefill_attention_group_size=self._prefill_attn_tp_size if self._dp8_prefill else self._attn_tp_size,
            prefill_moe_mode=self._prefill_layout_mode(),
            decode_moe_mode=self._decode_moe_mode(),
            decode_context_parallel=self._decode_context_parallel,
        ).declaration(decode_graph)

    def recurrent_state_owner(self):
        """Owner of the per-sequence KDA state the worker frees and snapshots.

        The worker holds no model name: it reads ``state_manager`` and
        ``slot_manager`` (both None until ``_build_model`` builds the pools)
        and calls ``free_sequences(ids)`` on what this returns. The pools are
        class-level, so the owner is the wrapper class itself."""
        return KimiLinearKDAWrapper

    def prefill_pool_layout(self):
        """K3's prefill prefix-pool geometry: the EXPANDED MLA K/V, not the latent.

        Pool attention reads K of ``qk_nope + qk_rope`` and V of ``v_head_dim``
        per LOCAL head (``_load_attn_modules`` already sharded them), while the
        Host KV keeps one 576-wide latent per token, so the pool cannot be
        sized from the Host geometry. ``layer_map`` maps an engine layer to its
        dense pool row, the same way the Host and GPU pools are mapped.

        K3.1 (DSA) is the other case: its pooled prefill is the SPARSE one,
        whose attention is the absorbed ``qv`` form over the 576-wide latent at
        page size 1 (``dsa_sparse_prefill``), and whose selection reads the
        index keys. So the pool holds one latent head and no V, and the index
        keys go in the pool's own indexer rows (the worker's
        ``_prefill_pool_layout`` declares those from the layers' indexers).
        Declaring the expanded heads there instead would size the pool for a
        kernel the DSA path never calls.

        Answerable with or without a resident model: the worker calls this
        while planning a wave, which happens in the decode phase where the
        model may be deep-freed.
        """
        cfg = self.loaded_model_config
        mla_layers = [
            layer_idx for layer_idx in range(cfg.num_hidden_layers)
            if cfg.is_mla_layer(layer_idx)
        ]
        rows = {layer_idx: row for row, layer_idx in enumerate(mla_layers)}
        layer_map = tuple(
            rows.get(layer_idx, -1)
            for layer_idx in range(cfg.num_hidden_layers)
        )
        sparse = bool(cfg.num_dsa_layers)
        if sparse and sorted(rows) != sorted(
            layer_idx for layer_idx in rows if cfg.is_dsa_layer(layer_idx)
        ):
            raise RuntimeError(
                "the prefill prefix pool needs every MLA layer of a DSA "
                "model to be indexer-gated: the pool keeps one latent row "
                "per MLA layer and the sparse prefill selects on every one "
                f"of them ({cfg.num_dsa_layers} DSA of {len(rows)} MLA)"
            )
        # Derived from the config, NOT from the module: the worker plans a
        # pooled wave at reservation time, which can fall in a phase window
        # where the model has been deep-freed and not rebuilt yet
        # (``self.model is None``), and reading a layer there is an
        # ``AttributeError: 'NoneType' object has no attribute 'model'``. Every
        # number below is a model constant that does not move with the phase:
        # the K/V widths are never sharded, and ``_load_attn_modules`` shards
        # the head count by exactly ``_attn_tp_size``, which is fixed for the
        # process. Same contract as the KDA state pools and as the worker's own
        # DSA ``_prefill_pool_layout`` cache: decided once, reused across phases.
        heads = int(cfg.num_attention_heads)
        if self._attn_tp_size > 1:
            heads //= self._attn_tp_size
        if sparse:
            layout = {
                "num_layers": len(mla_layers),
                "layer_map": layer_map,
                "num_kv_heads": 1,
                "k_head_dim": int(cfg.compressed_kv_dim),
                # No V row: the absorbed sparse attention reads the latent's
                # two halves out of the K row itself.
                "v_head_dim": 0,
            }
        else:
            layout = {
                "num_layers": len(mla_layers),
                "layer_map": layer_map,
                "num_kv_heads": heads,
                "k_head_dim": int(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
                "v_head_dim": int(cfg.v_head_dim),
            }
        if self.model is None:
            return layout
        # The module is the ground truth whenever it is resident, so compare
        # instead of trusting the derivation: a future sharding seam that
        # changes a head count or a width must fail here, where the pool is
        # sized, rather than corrupt pool rows it no longer matches.
        attn = self.model.model.layers[mla_layers[0]].self_attn
        attn = getattr(attn, "module", attn)
        if sparse:
            live = {
                "num_kv_heads": 1,
                "k_head_dim": int(attn.kv_lora_rank + attn.qk_rope_head_dim),
                "v_head_dim": 0,
            }
        else:
            live = {
                "num_kv_heads": int(attn.num_heads),
                "k_head_dim": int(
                    attn.qk_nope_head_dim + attn.qk_rope_head_dim
                ),
                "v_head_dim": int(attn.v_head_dim),
            }
        divergent = {
            key: (value, layout[key])
            for key, value in live.items() if value != layout[key]
        }
        if divergent:
            raise RuntimeError(
                "prefill pool layout derived from the config disagrees with "
                f"the resident MLA module (attn_tp_size={self._attn_tp_size}): "
                + ", ".join(
                    f"{key} module={module} config={config}"
                    for key, (module, config) in sorted(divergent.items())
                )
            )
        return layout

    @staticmethod
    def scatter_rows(x, group_size, group_rank):
        """Intra-group decode-MoE row scatter (M2b). Pure local slice — the
        group's rows are replicated across its G ranks, so no collective is
        needed. See moe_tp_reshard for the contract."""
        from .moe_tp_reshard import scatter_rows

        return scatter_rows(x, group_size, group_rank)

    @staticmethod
    def all_gather_rows(routed_local, num_rows, group_size, group_rank, group):
        """Intra-group decode-MoE row gather (M2b): reassemble the full group
        batch on every rank from each rank's routed slice over attn_tp_group."""
        from .moe_tp_reshard import all_gather_rows

        return all_gather_rows(
            routed_local, num_rows, group_size, group_rank, group
        )

    # ------------------------------------------------------------------ #
    #  Model build                                                        #
    # ------------------------------------------------------------------ #

    def _require_no_held_instances_for_build(self) -> None:
        """A new model skeleton never coexists with a held phase instance.

        A kept instance references the previous model and pins its device
        memory (resident shard, captured decode graphs, streamed buffers);
        building the next skeleton over that pin is what OOMed the K3.1
        4-node H20 startup. The holder must be retired
        (``phase_exit(..., RETIRE)``) before any rebuild.
        """
        held = [
            phase
            for phase, instance in (
                ("prefill", self.prefill_instance),
                ("decode", self.decode_instance),
            )
            if instance is not None
        ]
        if held:
            raise RuntimeError(
                f"Rank {self.rank}: _build_model while holding "
                f"{' and '.join(held)} instance(s) of the previous model; "
                "a hold never outlives the model it references — retire it "
                "before building a new skeleton"
            )

    def _build_model(self):
        from .model import KimiLinearForCausalLM

        self._require_no_held_instances_for_build()
        self._retire_dp8_prefill()
        start = time.perf_counter()
        cfg = self.loaded_model_config
        device = self.engine_config.Basic_Config.device_torch

        # Construct on META device: this allocates NO weight storage, so every
        # rank shares the single weight copy held in the parameter server's
        # shm (skeleton_state_dict) and its own GPU module tensors — we never
        # materialize a per-rank CPU copy of the 48B model (in particular the
        # 256 experts/layer are never allocated on the host).
        with torch.device("meta"):
            self.model = KimiLinearForCausalLM(cfg)
        self.model.gather_prefill_last_token_hidden = self.gather_prefill_last_token_hidden
        # A new model carries none of the previous one's attachments, so the
        # bookkeeping that says otherwise is dropped HERE, before any configure
        # step consults it to decide whether to stage something.
        self._reset_model_attached_state()
        logging.info(f"Rank {self.rank}: model skeleton constructed on meta "
                     f"({time.perf_counter() - start:.1f}s)")

        # 1. skeleton weights (embeddings, norms, gates, lm_head) — assigned
        #    from the shared shm storage (zero-copy across ranks).
        self._load_model_skeleton()

        # 2. attn/kda/shared module weights. Resident by default (they are
        #    small on the 48B); under stream_all_modules these are emptied
        #    instead and streamed from the ring like the routed experts.
        self._load_attn_modules()
        self._load_kda_modules()
        self._load_shared_expert_modules()

        # 2b. head-parallel KDA sub-group (M2a). Collective across ALL ranks;
        #     no-op when attention_group_size==1. Built before _config_kda_
        #     modules stamps it onto the KDA modules.
        self._build_attn_tp_group()
        # 2c. TP-shard the LatentMoE projections across the attention TP group
        #     (DECODE_CONCURRENCY_PLAN.md): -8.3 GiB/rank on the world16 K3.
        self._shard_latent_projections()
        # 2d. vocab-parallel embed_tokens / lm_head across the same group
        #     (slice 2): -3.84 GiB/rank. Before the lm_head hook is attached.
        self._shard_vocab_parallel()

        # 3. serving method injection + wrappers
        self._config_attn_modules()
        self._config_kda_modules()
        self._config_expert_modules()   # wrap routed experts as streamed
        self._config_block_residual()   # K3 Block Attention Residuals
        self._config_lm_head_hook()
        self._wrap_logits_output()

        # 4. KDA state pools
        kda_indices = [
            i for i in range(cfg.num_hidden_layers) if cfg.is_kda_layer(i)
        ]
        # M2a: the pools hold this rank's LOCAL heads (Hl == kda_num_heads for
        # G==1). The conv/recurrent kernels only ever see the local shard.
        kda_modules = [self.model.model.layers[i].self_attn.module for i in kda_indices]
        use_flashinfer = bool(kda_modules) and all(
            supports_flashinfer_kda_decode(
                module, device, torch.float32, torch.bfloat16
            ) for module in kda_modules
        )
        if use_flashinfer:
            for module in kda_modules:
                prepare_flashinfer_kda_conv_weight(module)
        KimiLinearKDAWrapper.init_state_pools(
            kda_indices,
            num_slots=self._kda_pool_slots,
            num_heads=self._attn_tp_hl,
            head_dim=cfg.kda_head_dim,
            conv_width=cfg.kda_conv_size,
            proj_size=self._attn_tp_hl * cfg.kda_head_dim,
            recurrent_layout="vk" if use_flashinfer else "kv",
            device=device,
            dtype=torch.bfloat16,
        )

        self.model.eval()
        self.model.to(device)
        # K3's Triton kernels (attention-residual mixer included) are
        # prewarmed by configure_prefill, before readiness.
        if self.rank == 0:
            logging.info(
                f"Kimi-Linear model configured in {time.perf_counter() - start:.1f}s "
                f"(EP {self.world_size}, {self.experts_per_rank} experts/rank, "
                f"KDA slots {self._kda_pool_slots})"
            )

    def _skeleton_ckpt_key(self, model_param_name):
        """`model.named_parameters()` name -> the key the parameter server used.

        The C++ parameter server keys `skeleton_state_dict_` by the CHECKPOINT
        name (Parameter_Server.cpp:357-397), and every K3 text tensor carries a
        `language_model.` prefix that `model.named_parameters()` does not
        (k3/tensor_map.py: K3_CKPT_PREFIX). The 48B checkpoint has no prefix, so
        this is the identity there and that path is unchanged.

        Translated in this direction, and in this one place — the single
        skeleton lookup below — deliberately:

          * model-name -> ckpt-name is a total function (prepend a constant).
            The reverse is not: K3's `skeleton_state_dict_` ALSO holds the 168
            unprefixed `vision_tower.` / `mm_projector.` tensors (they are in
            neither the name map nor the skeleton declaration, so the C++ side
            promotes them), and a strip-on-ingest pass would have to guess which
            keys are text before it could rewrite them.
          * one lookup per parameter, never two. A "try prefixed, else bare"
            probe would trade a genuinely missing tensor for a silent wrong-name
            hit somewhere in the 1026-name space, which is exactly the class of
            bug the reconciler exists to prevent.

        Imported INSIDE the K3 branch, like every other `.k3` use in this
        package: `k3/__init__.py` states that nothing is exported eagerly, and a
        module-level import would drag `k3.tensor_map` -> `k3.mxfp4_layout` ->
        `weight_reconciler` into every 48B run that merely imports the PSM.
        """
        if not self._is_k3:
            return model_param_name
        from .k3.tensor_map import k3_skeleton_key

        return k3_skeleton_key(model_param_name)

    def _load_model_skeleton(self):
        """Load non-module weights from the checkpoint state dict."""
        device = self.engine_config.Basic_Config.device_torch
        # Loaded via core_engine instead: self_attn (attn/kda), experts (stacked),
        # shared experts. Everything else (embed, norms, router gate, attn_res,
        # lm_head) comes from the checkpoint dict here.
        skip_fragments = (".self_attn.", ".block_sparse_moe.experts.",
                          ".block_sparse_moe.shared_experts.")
        n_loaded = 0
        missing = []
        for key, param in self.model.named_parameters():
            if any(f in key for f in skip_fragments):
                continue
            ckpt_key = self._skeleton_ckpt_key(key)
            if ckpt_key in self.skeleton_state_dict:
                # Materialize on GPU from the shared shm tensor (native dtype).
                tensor = self.skeleton_state_dict[ckpt_key]
                if (
                    self._attn_tp_size > 1
                    and not self._stream_all_modules
                    and ".mlp." in key
                ):
                    sub_name = key.split(".mlp.", 1)[1]
                    if sub_name in (
                        "gate_proj.weight",
                        "up_proj.weight",
                        "down_proj.weight",
                    ):
                        tensor = shard_shared_expert_tensor(
                            tensor,
                            sub_name,
                            self._attn_tp_size,
                            self._attn_tp_rank,
                        )
                _replace_param(self.model, key, tensor.to(device))
                n_loaded += 1
            elif param.is_meta:
                missing.append((key, ckpt_key))
        if missing:
            # Read the prefix from the constant the lookup actually used —
            # a duplicated literal here would keep printing "language_model."
            # after K3_CKPT_PREFIX changed, i.e. the diagnostic would misname
            # the very key it failed to find (adversarial-review W1).
            prefix = "(none)"
            if self._is_k3:
                from .k3.tensor_map import K3_CKPT_PREFIX

                prefix = K3_CKPT_PREFIX
            raise RuntimeError(
                f"Kimi-Linear skeleton: {len(missing)} params not found in "
                f"weight storage (still on meta). Each was looked up under its "
                f"CHECKPOINT key (prefix {prefix}); there is no bare-name "
                f"fallback, because a second probe would trade a missing tensor "
                f"for a silently wrong one. First failures as "
                f"(param, checkpoint key): {missing[:8]}"
            )
        if self._attn_tp_size > 1 and not self._stream_all_modules:
            for layer in self.model.model.layers:
                if hasattr(layer, "block_sparse_moe"):
                    continue
                mlp = getattr(layer, "mlp", None)
                if mlp is None or getattr(mlp, "gate_proj", None) is None:
                    continue
                local_intermediate = int(mlp.gate_proj.weight.shape[0])
                mlp.intermediate_size = local_intermediate
                mlp.gate_proj.out_features = local_intermediate
                mlp.up_proj.out_features = local_intermediate
                mlp.down_proj.in_features = local_intermediate
                mlp._tp_size = self._attn_tp_size
                mlp._tp_group = self._attn_tp_group
        if self.rank == 0:
            logging.info(f"Skeleton: {n_loaded} tensors loaded from shared storage")

    def _clear_streamed_params(self, module):
        """Empty a module's params so meta is cleared and `model.to(device)` is
        safe; the copy engine fills them from the ring per forward.

        Same contract as `_config_expert_modules` — `p.data =` cannot
        materialize a meta parameter, so the Parameter object is swapped.
        """
        device = self.engine_config.Basic_Config.device_torch
        for name, _ in list(module.named_parameters()):
            _replace_param(module, name, torch.empty(0, device=device))

    def _load_attn_modules(self):
        device = self.engine_config.Basic_Config.device_torch
        cfg = self.loaded_model_config
        for layer_idx in range(cfg.num_hidden_layers):
            if cfg.is_kda_layer(layer_idx):
                continue
            attn = self.model.model.layers[layer_idx].self_attn
            if self._stream_all_modules:
                self._clear_streamed_params(attn)
                continue
            tensors = self.core_engine.get_tensor(f"attn_{layer_idx}")
            replicate_q = self._dcp_replicate_q_proj and cfg.is_dsa_layer(layer_idx)
            if replicate_q:
                if attn.num_heads % self._attn_tp_size:
                    raise ValueError("DSA query heads must be divisible by the attention group size")
                # Prefill needs its contiguous, interleaved TP-local K/V rows.
                # Decode additionally needs K rows for every query head.
                kv_shape = (
                    attn.num_heads * (attn.qk_nope_head_dim + attn.v_head_dim),
                    attn.kv_lora_rank,
                )
                q_shape = (attn.num_heads * attn.q_head_dim, attn.q_lora_rank)
                for name, shape in (("kv_b_proj.weight", kv_shape), ("q_b_proj.weight", q_shape)):
                    weight = tensors[name]
                    if weight.shape != shape or weight.dtype != torch.bfloat16:
                        raise ValueError(
                            f"Replicated DSA queries require BF16 {name} of shape {shape}; "
                            f"got {weight.dtype} {tuple(weight.shape)}"
                        )
                keys = tensors["kv_b_proj.weight"].view(attn.num_heads, -1, attn.kv_lora_rank)
                attn.register_buffer(
                    "_dcp_w_uk", keys[:, :attn.qk_nope_head_dim].contiguous().to(device),
                    persistent=False,
                )
            for name, p in list(attn.named_parameters()):
                if name in tensors:
                    tensor = tensors[name]
                    if self._attn_tp_size > 1 and not (replicate_q and name == "q_b_proj.weight"):
                        tensor = shard_mla_tensor(
                            tensor,
                            name,
                            self._attn_tp_size,
                            self._attn_tp_rank,
                        )
                    _replace_param(attn, name, tensor.to(device=device))
                elif self.rank == 0:
                    logging.warning(f"attn_{layer_idx}: missing tensor {name}")
            if self._attn_tp_size > 1:
                local_heads = attn.num_heads // self._attn_tp_size
                if not replicate_q:
                    attn.num_heads = local_heads
                attn.num_key_value_heads = local_heads
                attn.num_key_value_groups = 1
                if hasattr(attn, "q_b_proj"):
                    attn.q_b_proj.out_features = attn.q_b_proj.weight.size(0)
                if hasattr(attn, "q_proj"):
                    attn.q_proj.out_features = (
                        local_heads * attn.q_head_dim
                    )
                attn.kv_b_proj.out_features = local_heads * (
                    attn.qk_nope_head_dim + attn.v_head_dim
                )
                if hasattr(attn, "g_proj"):
                    attn.g_proj.out_features = (
                        local_heads * attn.v_head_dim
                    )
                attn.o_proj.in_features = local_heads * attn.v_head_dim

    def _bind_dsa_query_projections(self, *, decode):
        """Select the phase's view of the resident query slab before its first forward."""
        if not self._dcp_replicate_q_proj:
            return
        cfg = self.loaded_model_config
        for idx in range(cfg.num_hidden_layers):
            if cfg.is_dsa_layer(idx):
                attn = self.model.model.layers[idx].self_attn.module
                rows = attn._dsa_decode_qa_sizes[0]
                weight = attn._dsa_decode_qa_weight[:rows]
                if not decode:
                    weight = shard_mla_tensor(
                        weight, "q_b_proj.weight", self._attn_tp_size, self._attn_tp_rank
                    )
                _replace_param(attn.q_b_proj, "weight", weight)
                attn.q_b_proj.out_features = weight.size(0)
                attn.num_heads = weight.size(0) // attn.q_head_dim

    def _latent_projections_sharded(self):
        return bool(getattr(self, "_latent_tp_sharded", False))

    def _plans_latent_tp_sharding(self):
        """Whether ``_shard_latent_projections`` shards this deployment
        (``planner.plans_latent_tp_sharding``): known before the model is
        built, so the prefill mode can be chosen first."""
        from batchgen.models.moonshotai.kimi_linear.planner import (
            plans_latent_tp_sharding,
        )

        return plans_latent_tp_sharding(
            is_k3=self._is_k3,
            module_batching_config=self.engine_config.Module_Batching_Config,
            attention_group_size=self._attn_tp_size,
        )

    def _shard_vocab_parallel(self):
        """Replace ``embed_tokens`` / ``lm_head`` by vocab-parallel modules that
        keep this rank's ``[c*V/G, (c+1)*V/G)`` rows (planner
        ``k3_shard_vocab_parallel``, TP8 K3 on H200). The lookup all_reduces
        and the head all_gathers over the attention TP group, so callers see
        the same tensors as before (see vocab_parallel.py)."""
        self._vocab_tp_sharded = False
        G = self._attn_tp_size
        want = bool(getattr(
            self.engine_config.Module_Batching_Config,
            "k3_shard_vocab_parallel", False,
        ))
        if not (self._is_k3 and want and G > 1 and self._attn_tp_group is not None):
            return
        from .vocab_parallel import (
            VocabParallelEmbedding,
            VocabParallelLMHead,
            vocab_shard_bounds,
        )
        device = self.engine_config.Basic_Config.device_torch
        embed = self.model.model.embed_tokens
        head = self.model.lm_head
        vocab = int(embed.weight.shape[0])
        start, end = vocab_shard_bounds(vocab, G, self._attn_tp_rank)
        hosts = {}
        for key in ("model.embed_tokens.weight", "lm_head.weight"):
            ckpt_key = self._skeleton_ckpt_key(key)
            host = self.skeleton_state_dict.get(ckpt_key)
            if host is None:
                raise RuntimeError(
                    f"{key} is not in the skeleton state dict (looked up {ckpt_key})")
            if int(host.shape[0]) != vocab:
                raise RuntimeError(
                    f"{key} has {host.shape[0]} rows, expected the vocab size {vocab}")
            hosts[key] = host
        freed = (embed.weight.numel() * embed.weight.element_size()
                 + head.weight.numel() * head.weight.element_size())
        self.model.model.embed_tokens = VocabParallelEmbedding(
            hosts["model.embed_tokens.weight"][start:end].contiguous().to(device=device),
            start, self._attn_tp_group, padding_idx=getattr(embed, "padding_idx", None),
        )
        self.model.lm_head = VocabParallelLMHead(
            hosts["lm_head.weight"][start:end].contiguous().to(device=device),
            vocab, G, self._attn_tp_group,
        )
        freed -= (self.model.model.embed_tokens.weight.numel() + self.model.lm_head.weight.numel()) \
            * self.model.lm_head.weight.element_size()
        del embed, head
        self._vocab_tp_sharded = True
        torch.cuda.empty_cache()
        if self.rank == 0:
            logging.info(
                "[K3] embed_tokens/lm_head vocab-parallel over TP%d: rows [%d, %d) of %d, "
                "%.2f GiB/rank released", G, start, end, vocab, freed / (1024 ** 3),
            )

    def _shard_latent_projections(self):
        """Keep only this rank's column slice of ``routed_expert_down_proj``
        and output-column slice of ``routed_expert_up_proj`` on the GPU.

        Enabled by the planner (``k3_shard_latent_projections``) on TP8 K3.
        The skeleton loader materialized the full tensors; the shm host
        tensors stay referenced so streamed-SP8 prefill (row-sharded tokens,
        needs the full projections) can build temporary full modules per
        phase. Resident decode / resident-EP prefill consume the slices
        through ``ResidentEPMXFP4MoELayer`` (set_latent_tp).
        """
        self._latent_tp_sharded = False
        self._latent_full_host = {}
        G = self._attn_tp_size
        if not self._latent_tp_planned:
            return
        if self._attn_tp_group is None:
            raise RuntimeError(
                "latent projections are planned TP-sharded, but the attention "
                "TP group was not built; the prefill mode was chosen for "
                "sharded projections"
            )
        device = self.engine_config.Basic_Config.device_torch
        c = self._attn_tp_rank
        n_layers = 0
        freed = 0
        for layer_idx, layer in enumerate(self.model.model.layers):
            moe = getattr(layer, "block_sparse_moe", None)
            down = getattr(moe, "routed_expert_down_proj", None) if moe is not None else None
            up = getattr(moe, "routed_expert_up_proj", None) if moe is not None else None
            if down is None or up is None:
                continue
            k_latent = int(down.weight.shape[0])
            hidden_size = int(down.weight.shape[1])
            if tuple(up.weight.shape) != (hidden_size, k_latent):
                raise RuntimeError("latent down/up projections must have reciprocal full shapes")
            if k_latent % G != 0:
                raise RuntimeError(
                    f"latent width {k_latent} is not divisible by the TP size {G}")
            cols = k_latent // G
            if hidden_size % G != 0:
                raise RuntimeError(
                    f"hidden width {hidden_size} is not divisible by the TP size {G}")
            h_cols = hidden_size // G
            for name, module, slicer in (
                ("routed_expert_down_proj", down,
                 lambda w, _c=c, _cols=cols: w[_c * _cols:(_c + 1) * _cols, :]),
                ("routed_expert_up_proj", up,
                 lambda w, _c=c, _h_cols=h_cols: w[_c * _h_cols:(_c + 1) * _h_cols, :]),
            ):
                key = f"model.layers.{layer_idx}.block_sparse_moe.{name}.weight"
                ckpt_key = self._skeleton_ckpt_key(key)
                host = self.skeleton_state_dict.get(ckpt_key)
                if host is None:
                    raise RuntimeError(
                        f"latent projection {key} is not in the skeleton state dict "
                        f"(looked up {ckpt_key})")
                self._latent_full_host[(layer_idx, name)] = host
                freed += module.weight.numel() * module.weight.element_size()
                _replace_param(module, "weight", slicer(host).contiguous().to(device=device))
                freed -= module.weight.numel() * module.weight.element_size()
            down.out_features = cols
            up.in_features = k_latent
            up.out_features = h_cols
            n_layers += 1
        self._latent_tp_sharded = n_layers > 0
        if self._latent_tp_sharded:
            torch.cuda.empty_cache()
            if self.rank == 0:
                logging.info(
                    "[K3] latent projections TP%d-sharded on %d MoE layers: "
                    "%.2f GiB/rank released", G, n_layers, freed / (1024 ** 3))

    def _streamed_full_latent_projection(self, layer_idx, name):
        """Temporary full-weight module for streamed-SP8 prefill (its rows are
        sharded across the node, so it needs the unsharded projection). Built
        from the shm host tensor per prefill phase inside an isolated MemPool
        (preventing allocator fragmentation across prefill->decode switches),
        and dropped on release."""
        cache = getattr(self, "_streamed_full_latent", None)
        if cache is None:
            cache = self._streamed_full_latent = {}
        mod = cache.get((layer_idx, name))
        if mod is None:
            host = self._latent_full_host[(layer_idx, name)]
            device = self.engine_config.Basic_Config.device_torch
            mod = torch.nn.Linear(host.shape[1], host.shape[0], bias=False, device="meta")
            if torch.cuda.is_available() and hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda, "use_mem_pool"):
                pool = getattr(self, "_streamed_full_latent_mempool", None)
                if pool is None:
                    pool = self._streamed_full_latent_mempool = torch.cuda.MemPool()
                with torch.cuda.use_mem_pool(pool):
                    w = host.to(device=device)
            else:
                w = host.to(device=device)
            _replace_param(mod, "weight", w)
            cache[(layer_idx, name)] = mod
        return mod

    def _drop_streamed_full_latent_projections(self):
        cache = getattr(self, "_streamed_full_latent", None)
        if cache:
            cache.clear()
        self._streamed_full_latent_mempool = None

    def _build_attn_tp_group(self):
        """Build the head-parallel (KDA TP) NCCL sub-groups (M2a).

        COLLECTIVE: every rank creates every group, in the same order, and
        keeps the one it belongs to as ``self._attn_tp_group``. The global
        PyNccl communicator (``self._comm``, EP-32) is untouched; this is a
        separate torch NCCL group, exactly like the worker's own
        ``dist.new_group`` usage.

        Two node-local families, each built only when the layout has the
        group: the attention groups (activation collectives) and the streamed
        expert groups (weight assembly). No-op when both sizes are 1.
        """
        if self._attn_tp_size <= 1 and self._streamed_expert_group_size <= 1:
            return
        # The topology the live groups were built for. It is immutable for the
        # life of the process today (both values are fixed at construction),
        # so a later call that disagrees is a lifecycle error, not a request
        # to rebuild: say so by name instead of handing back groups that no
        # longer describe the world.
        signature = (
            int(self.world_size),
            int(self._attn_tp_size),
            int(self._streamed_expert_group_size),
        )
        if self._attn_tp_groups_built:
            if signature != self._attn_tp_group_signature:
                raise RuntimeError(
                    "attention TP topology changed in-process after the NCCL "
                    "sub-groups were built: they were created for "
                    "(world_size, attention_group_size, "
                    "streamed_expert_group_size)="
                    f"{self._attn_tp_group_signature} and this call asks for "
                    f"{signature}. The groups are world-level and cannot be "
                    "rebuilt here (torch drops a group only at "
                    "destroy_process_group, which no phase switch calls, and "
                    "the live ones are already baked into captured decode "
                    "graphs), so the new topology is refused rather than "
                    "silently served with the old communicators."
                )
            # Build ONCE per process. A NCCL sub-group is a world-level
            # resource: ``dist.new_group`` keeps every group it creates in
            # torch's global registry for the life of the process (only
            # ``destroy_process_group`` drops one, which no phase switch
            # calls), and each communicator's device buffers live OUTSIDE the
            # caching allocator. ``_build_model`` runs again on every rebuild
            # of a phase instance, so rebuilding these groups there added a
            # fresh set of communicators per cycle that nothing held, nothing
            # freed, and no torch counter could see — a driver-level leak that
            # only surfaced as an OOM at the largest later allocation (the KV
            # pool's ``cuMemCreate``). Unlike the model-attached state, these
            # are deliberately NOT reset by ``_reset_model_attached_state``:
            # the world did not change, so the groups are still the right ones.
            #
            # Collective-safe: ``new_group`` must be called by every rank in
            # the same order, and this flag records THIS process's own build —
            # every rank therefore takes the same branch on the same rebuild.
            return
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError(
                "attention_group_size>1 needs torch.distributed initialized "
                "(head-parallel KDA builds NCCL sub-groups at configure time)."
            )
        G = self._attn_tp_size
        if G > 1:
            for g in range(self.world_size // G):
                grp = dist.new_group(ranks=list(range(g * G, (g + 1) * G)))
                if g == self._attn_tp_group_id:
                    self._attn_tp_group = grp
        # Streamed weight assembly runs over the expert group and never reuses
        # an attention group, even when both are the same ranks.  The prefetch
        # thread can otherwise enqueue a weight all-gather after one rank has
        # already entered the next attention all-reduce, which is an invalid
        # NCCL ordering even though both collectives are node-local.
        M = self._streamed_expert_group_size
        if M > 1:
            for g in range(self.world_size // M):
                grp = dist.new_group(ranks=list(range(g * M, (g + 1) * M)))
                if g == self._streamed_expert_group_id:
                    self._weight_tp_group = grp
        self._build_cross_weight_group()
        if self._decode_comm_backend in ("custom_ar", "mixed_comm"):
            from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
                DecodeTPCommunicator,
            )

            # Register decode collective buffers before any decode graph capture.
            self._decode_tp_comm = DecodeTPCommunicator(
                self._attn_tp_group, self.engine_config.Basic_Config.device_torch,
                backend=self._decode_comm_backend,
                enable_cake_gemm=(self._decode_comm_backend == "mixed_comm"),
            )
        # Every family is up; later rebuilds reuse them (see the guard above),
        # and the signature records the topology they belong to.
        self._attn_tp_groups_built = True
        self._attn_tp_group_signature = signature

    def _build_cross_weight_group(self):
        """Build the eight cross-node weight groups (hierarchical GDR only).

        COLLECTIVE, like the two node-local families above: every rank creates
        all eight groups in the same order and keeps the one it belongs to.
        They are created LAST so that the creation order of the attention and
        node-local weight groups is unchanged for host_rdma.

        Group ``g`` is ``[g + n*8 for n in range(num_nodes)]`` — local TP slot
        ``g`` on each node, i.e. exactly the ranks that need experts
        ``[112g, 112(g+1))``. Its source is local slot ``g`` on node
        ``(g * num_nodes) // 8``, so the eight sources spread evenly over the
        nodes (two per node on four nodes, four per node on two nodes) and
        every node drives an egress stream instead of one node fanning out all
        896 experts.
        """
        if not self._hierarchical_gdr:
            return
        import torch.distributed as dist

        G = self._attn_tp_size
        num_nodes = self.world_size // G
        for g in range(G):
            grp = dist.new_group(
                ranks=[g + node * G for node in range(num_nodes)]
            )
            if g == self._attn_tp_rank:
                self._cross_weight_group = grp
                self._cross_weight_root = ((g * num_nodes) // G) * G + g
        self._cross_weight_source = (
            self.global_rank == self._cross_weight_root
        )

    def cross_seam_enabled(self) -> bool:
        """The copy engine owns the cross-node payload transport (S3b)."""
        return self._cross_seam

    def cross_seam_transport(self):
        """(group, source root, is_source) of this member's cross group."""
        return (
            self._cross_weight_group,
            self._cross_weight_root,
            self._cross_weight_source,
        )

    def _head_shard_kda_tensor(self, name, tensor):
        """Slice a KDA weight/param to this rank's head shard (M2a, G>1).

        head block = [rank%G * Hl : +Hl]; projection block = that * head_dim.
          * f_a_proj / g_a_proj / o_norm : REPLICATE (per-head over head_dim
            or a shared low-rank latent) -> no slice.
          * o_proj                       : COLS (dim1) -> row-parallel, summed
            by the all_reduce in serving_modules.
          * A_log                         : per-HEAD, sliced on the FLATTENED
            head axis (the 48B checkpoint ships it as (1, 1, H, 1) -- heads on
            axis 2, NOT axis 0 -- so a dim-0 slice empties every rank but rank 0
            into a null-pointer tensor that the fla gate kernel dereferences;
            G=8 prefill IMA, bug_log 2026-08-14).
          * b_proj                        : per-HEAD rows [lo:hi] ((H, hidden)).
          * everything else (q/k/v_proj, {q,k,v}_conv1d weight+bias, f_b_proj,
            g_proj, g_b_proj, dt_bias): per-(head*head_dim) rows [rlo:rhi].
        """
        hd = self._attn_tp_head_dim
        lo = self._attn_tp_rank * self._attn_tp_hl
        hi = lo + self._attn_tp_hl
        rlo, rhi = lo * hd, hi * hd
        base = name.split(".")[0]
        if base in ("f_a_proj", "g_a_proj", "o_norm"):
            return tensor
        if base == "o_proj":
            return tensor[:, rlo:rhi]
        if base == "A_log":
            # The fla gate kernel reads A_log FLAT as A_log[i_h] (one log-decay
            # scalar per head). Its stored shape is (1, 1, H, 1) on the 48B
            # checkpoint, so slice the flattened head axis -- a dim-0 slice
            # (tensor[lo:hi]) hits the size-1 leading axis and returns 0 rows.
            # A_log LAYOUT differs only in its checkpoint padding: 48B stores
            # one value per head (sometimes as (1,1,H,1)); K3 stores the same
            # per-head vector padded from 96 to 128 entries.  K3's padding is
            # not a per-head-dimension parameter: every rank must receive its
            # own slice of the first 96 values, or all TP ranks would consume
            # rank 0's decay constants.
            from .k3.tensor_map import K3_A_LOG_PADDED_LEN

            a = tensor.reshape(-1)
            n = self._attn_tp_hl * self._attn_tp_size
            if a.numel() == n or (
                getattr(self, "_is_k3", False)
                and a.numel() == K3_A_LOG_PADDED_LEN
                and n < a.numel()
            ):
                return a[lo:hi]
            raise ValueError(
                f"A_log has {a.numel()} elements (shape {tuple(tensor.shape)}); "
                f"expected kda_num_heads={n} or K3's padded length "
                f"{K3_A_LOG_PADDED_LEN}"
            )
        if base == "b_proj":
            return tensor[lo:hi]
        return tensor[rlo:rhi]

    def _load_kda_modules(self):
        device = self.engine_config.Basic_Config.device_torch
        cfg = self.loaded_model_config
        for layer_idx in range(cfg.num_hidden_layers):
            if not cfg.is_kda_layer(layer_idx):
                continue
            kda = self.model.model.layers[layer_idx].self_attn
            if self._stream_all_modules:
                self._clear_streamed_params(kda)
                continue
            tensors = self.core_engine.get_tensor(f"kda_attn_{layer_idx}")
            for name, p in list(kda.named_parameters()):
                if name in tensors:
                    t = tensors[name]
                    if self._attn_tp_size > 1 or (self._is_k3 and name == "A_log"):
                        t = self._head_shard_kda_tensor(name, t).contiguous()
                    _replace_param(kda, name, t.to(device=device))
                elif self.rank == 0:
                    logging.warning(f"kda_attn_{layer_idx}: missing tensor {name}")
            if self._attn_tp_size > 1:
                # After sharding, this module owns Hl heads: the serving math
                # (reshapes, conv/recurrent grids) reads num_heads/num_k_heads.
                kda.num_heads = kda.num_k_heads = self._attn_tp_hl

    def _load_shared_expert_modules(self):
        device = self.engine_config.Basic_Config.device_torch
        cfg = self.loaded_model_config
        for layer_idx in range(cfg.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            if not hasattr(layer, "block_sparse_moe"):
                continue
            shared = layer.block_sparse_moe.shared_experts
            if shared is None:
                continue
            if self._stream_all_modules:
                # Wrapped as a streamed expert in _config_expert_modules;
                # ExpertWrapperBase turns expert_idx=-1 into the module key
                # "shared_expert_{L}" the parameter server already serves.
                self._clear_streamed_params(shared)
                continue
            tensors = self.core_engine.get_tensor(f"shared_expert_{layer_idx}")
            for name, p in list(shared.named_parameters()):
                if name in tensors:
                    tensor = tensors[name]
                    if self._attn_tp_size > 1:
                        tensor = shard_shared_expert_tensor(
                            tensor,
                            name,
                            self._attn_tp_size,
                            self._attn_tp_rank,
                        )
                    _replace_param(shared, name, tensor.to(device=device))
                elif self.rank == 0:
                    logging.warning(f"shared_expert_{layer_idx}: missing {name}")
            if self._attn_tp_size > 1:
                local_intermediate = shared.gate_proj.weight.shape[0]
                shared.intermediate_size = local_intermediate
                shared.gate_proj.out_features = local_intermediate
                shared.up_proj.out_features = local_intermediate
                shared.down_proj.in_features = local_intermediate

    # ------------------------------------------------------------------ #
    #  Serving method injection                                           #
    # ------------------------------------------------------------------ #

    def _decode_kv_ownership(self):
        """Which rank of the decode attention group holds each KV token, from
        the planned layout: whole KV pages dealt round-robin over the group
        under context parallel (design v2, section 2); None when the group
        replicates the KV."""
        if not self._decode_context_parallel:
            return None
        attention = self.engine_config.Basic_Config.server_layout.decode.attention
        from batchgen.ops.attention.mla import paged_decode

        if not paged_decode.supports_context_parallel():
            raise ValueError(
                f"decode attention {attention.render()} (context-parallel KV) "
                "is implemented on Blackwell only: this device's MLA decode "
                "returns no LSE the partials can be merged by"
            )
        page_size = int(self.engine_config.Device_Paged_KV_Config.page_size)
        return KVOwnership(int(attention.group_size), page_size)

    def _config_attn_modules(self):
        cfg = self.loaded_model_config
        kv_shard = kv_shard_for(
            self._decode_kv_ownership(), self._attn_tp_rank, self._attn_tp_group,
            replicated_query_heads=cfg.num_attention_heads if self._dcp_replicate_q_proj else None,
        )
        self._decode_kv_shard = kv_shard
        for layer_idx in range(cfg.num_hidden_layers):
            if cfg.is_kda_layer(layer_idx):
                continue
            attn = self.model.model.layers[layer_idx].self_attn
            attn.mla_prefill_nope = types.MethodType(mla_prefill_nope, attn)
            attn.mla_prefill_nope_prepacked = types.MethodType(
                mla_prefill_nope_prepacked, attn
            )
            attn.mla_decoding_nope_with_pagekv = types.MethodType(
                mla_decoding_nope_with_pagekv, attn
            )
            # M3 Slice 3: expands a committed latent into this layer's pool
            # slots through the SAME kv_b_proj the prefill path uses.
            attn.mla_materialize_pool_segment = types.MethodType(
                mla_materialize_pool_segment, attn
            )
            if getattr(attn, "indexer", None) is not None:
                # K3.1: the auxiliary region's pages ARE the index keys, so
                # the second half of a dual-region prefix load is a write into
                # this layer's indexer pool row.
                attn.dsa_materialize_pool_segment_index_keys = types.MethodType(
                    dsa_materialize_pool_segment_index_keys, attn
                )
                if not self._stream_all_modules:
                    packed = fuse_dsa_decode_projections(attn)
                    if self._dcp_replicate_q_proj and not packed:
                        raise RuntimeError("Replicated DSA queries require BF16 decode projection slabs")
            attn.attn_tp_size = self._attn_tp_size
            attn.attn_tp_rank = self._attn_tp_rank
            attn.attn_tp_group = self._attn_tp_group
            attn.kv_shard = kv_shard
            self.model.model.layers[layer_idx].self_attn = KimiLinearAttnWrapper(
                attn, layer_idx, self.core_engine, self.engine_config,
                self.model_config, persistent=not self._stream_all_modules,
            )

    def _config_kda_modules(self):
        cfg = self.loaded_model_config
        for layer_idx in range(cfg.num_hidden_layers):
            if not cfg.is_kda_layer(layer_idx):
                continue
            kda = self.model.model.layers[layer_idx].self_attn
            kda.kda_prefill_serving = types.MethodType(kda_prefill_serving, kda)
            kda.kda_decode_serving = types.MethodType(kda_decode_serving, kda)
            if self._is_k3 and not self._stream_all_modules:
                # Both phases share the slab and its projection weight views.
                fuse_kda_decode_projections(kda)
            # M2a: stamp the head-parallel context the serving methods read
            # (attn_tp_size==1 -> the o_proj all_reduce is skipped, unchanged).
            kda.attn_tp_size = self._attn_tp_size
            kda.attn_tp_rank = self._attn_tp_rank
            kda.attn_tp_group = self._attn_tp_group
            kda.Hl = self._attn_tp_hl
            self.model.model.layers[layer_idx].self_attn = KimiLinearKDAWrapper(
                kda, layer_idx, self.core_engine, self.engine_config,
                self.model_config, persistent=not self._stream_all_modules,
            )

    def _config_expert_modules(self):
        """Wrap routed experts as streamed (host-offloaded) BF16 experts and
        inject the pure-DP MoE forward. Shared experts stay resident.

        Routed-expert weights are NOT resident: KimiLinearExpertWrapper
        (persistent=False) streams each expert from the copy-engine buffer per
        forward. Expert module params are emptied here so meta is cleared and
        `model.to(device)` is safe; the copy engine fills them per step.
        """
        device = self.engine_config.Basic_Config.device_torch
        cfg = self.loaded_model_config
        # MXFP4 (K3) experts declare the checkpoint's packed/scale names and
        # need the validating wrapper; BF16 (48B) experts keep the plain one.
        from .k3.mxfp4_expert import K3MXFP4Expert, KimiK3MXFP4ExpertWrapper

        for layer_idx in range(cfg.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            if not hasattr(layer, "block_sparse_moe"):
                continue
            moe = layer.block_sparse_moe
            if moe.experts is not None:
                for e_idx in range(len(moe.experts)):
                    expert = moe.experts[e_idx]
                    if expert is None:
                        continue
                    # Clear meta/params -> empty GPU tensors (streamed later).
                    # (`p.data =` cannot materialize meta params — swap the
                    # Parameter object via _replace_param instead.)
                    for name, _ in list(expert.named_parameters()):
                        _replace_param(expert, name,
                                       torch.empty(0, device=device))
                    wrapper_cls = (
                        KimiK3MXFP4ExpertWrapper
                        if isinstance(expert, K3MXFP4Expert)
                        else KimiLinearExpertWrapper
                    )
                    moe.experts[e_idx] = wrapper_cls(
                        expert, layer_idx, e_idx, self.core_engine,
                        self.engine_config, self.model_config,
                        persistent=False,
                    )
            shared = getattr(moe, "shared_experts", None)
            if self._stream_all_modules and shared is not None:
                # expert_idx=-1 -> module_key "shared_expert_{L}"
                # (ExpertWrapperBase._build_module_key), which is exactly the
                # key the parameter server registers for this module. Params
                # were emptied in _load_shared_expert_modules.
                moe.shared_experts = KimiLinearExpertWrapper(
                    shared, layer_idx, -1, self.core_engine,
                    self.engine_config, self.model_config,
                    persistent=False,
                )
            elif shared is not None and self._attn_tp_size > 1:
                shared._tp_size = self._attn_tp_size
                shared._tp_group = self._attn_tp_group
            # M2b: stamp the head-parallel (TP) context the resident-EP decode
            # forward reads for the intra-group token scatter/gather. G==1 leaves
            # attn_tp_size==1, so moe_forward_resident_ep_decode skips it and the
            # validated pure-DP path is byte-identical.
            moe.attn_tp_size = self._attn_tp_size
            moe.attn_tp_rank = self._attn_tp_rank
            moe.attn_tp_group = self._attn_tp_group
            moe.forward = types.MethodType(moe_forward_serving, moe)

    def _config_block_residual(self):
        """Wire K3's Block Attention Residuals into the serving path.

        No-op unless ``attn_res_block_size`` is set: the 48B keeps the classic
        pre-norm residual body and its ``(hidden_states,)`` 1-tuple return.

        For K3 two things are installed, because the two phases reach the
        decoder stack through different callers:

          * every decoder layer's ``forward`` -> ``decoder_layer_forward_
            block_residual``. DECODE arrives via ``KimiLinearModel.forward``,
            which threads ``block_residual`` explicitly, and is passed straight
            through. PREFILL arrives from the worker's prepack loop, which
            drives the layers itself, passes no ``block_residual`` and keeps
            only ``layer_outputs[0]``; that caller gets the carrier.
          * a pre-hook on ``model.norm`` applying the OUTPUT depth mix before
            the final norm (mixer-then-norm). The worker calls ``norm``
            directly, so this is the only seam where the output stage can run;
            it no-ops for the explicit path, which has already mixed.

        Both are pure wiring — the layer body itself is ``model.py``'s
        ``_forward_attn_residual`` in either case.
        """
        cfg = self.loaded_model_config
        if getattr(cfg, "attn_res_block_size", None) is None:
            return
        BlockResidualCarrier.configure(cfg.num_hidden_layers,
                                       cfg.attn_res_block_size)
        for layer in self.model.model.layers:
            layer.forward = types.MethodType(
                decoder_layer_forward_block_residual, layer
            )
        self.model.model.norm.register_forward_pre_hook(
            make_output_block_residual_pre_hook(self.model.model)
        )
        if self.rank == 0:
            logging.info(
                f"Block Attention Residuals wired: {cfg.num_hidden_layers} "
                f"layers, block size {cfg.attn_res_block_size}"
            )

    def _lm_head_forward_pre_hook(self, module, input):
        return input[0][:, -1, :].unsqueeze(1)

    def _config_lm_head_hook(self):
        self.model.lm_head.register_forward_pre_hook(
            self._lm_head_forward_pre_hook
        )

    def _wrap_logits_output(self):
        """Worker expects HF-style outputs with .logits; our forward returns a
        raw tensor — wrap it."""
        model = self.model
        orig_forward = model.forward

        def forward_with_logits(self, *args, **kwargs):
            # The worker passes attention_mask=None; it would ride **kwargs
            # into the decoder-layer call and collide with the model's own
            # explicit attention_mask= argument (TypeError: multiple values).
            # Drop it here to keep model.py parity-clean.
            kwargs.pop("attention_mask", None)
            logits = orig_forward(*args, **kwargs)
            return types.SimpleNamespace(logits=logits)

        model.forward = types.MethodType(forward_with_logits, model)

    def phase_enter(self, key: PhaseKey, ctx: PhaseEnterContext):
        """Enter ``key.phase`` and return its ``(model, weight_copy_task)``.

        A kept phase instance is activated in place; otherwise the existing
        configure method builds it. Decode context is validated before either
        path so a caller cannot silently build buffers with missing sizing.
        """
        if key.phase == "prefill":
            if self.prefill_instance is not None:
                return self.activate_prefill()
            return self.configure_prefill()
        if key.phase == "decode":
            if ctx.comm is None:
                raise ValueError(
                    "decode phase_enter requires PhaseEnterContext.comm"
                )
            if ctx.max_num_seq is None:
                raise ValueError(
                    "decode phase_enter requires PhaseEnterContext.max_num_seq"
                )
            if self.decode_instance is not None:
                return self.activate_decoding()
            return self.configure_decoding(
                padding_bsz=ctx.max_num_seq, comm=ctx.comm
            )
        raise ValueError(f"phase_enter: unsupported phase {key.phase!r}")

    def admit(self, key: PhaseKey, ctx: AdmitContext) -> None:
        """Prepare one admission wave for the live phase instance.

        Kimi-Linear has no manager-owned per-wave reset or buffer-init helper;
        its streamed prefill buffer is phase-enter state and is initialized by
        ``_enter_prefill``. Decode admission is worker-owned because KV
        allocation and local row placement do not belong to this manager.
        """
        if key.phase == "prefill":
            return
        if key.phase == "decode":
            return
        raise ValueError(f"admit: unsupported phase {key.phase!r}")

    def phase_exit(self, key: PhaseKey, mode: ExitMode) -> None:
        """Leave ``key.phase`` in ``mode`` while retaining reusable state.

        One model serves both phases, so RETIRE of either phase retires that
        model: what the configure steps attached to it (the streamed-SP8
        buffer and its pending prefetch, the resident EP shard and the decode
        graph that bakes its addresses) is released while the model is still
        reachable, and both instance tuples go with it, so no kept instance
        outlives the model the worker's ``deep_free_model_memory`` then frees.
        Decode SUSPEND unmaps the resident arena unless prefill needs
        exactly the same partition; the resident layers, pointer tables
        and captured decode graphs are kept for the next activation, which
        maps and refills the shard in place. KDA state pools are
        manager-owned and survive so the next activation keeps recurrent and
        convolution state intact.
        """
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"phase_exit: unsupported phase {key.phase!r}")
        if mode is not ExitMode.RETIRE and mode is not ExitMode.SUSPEND:
            raise ValueError(f"phase_exit: unsupported mode {mode!r}")
        if key.phase == "prefill" and hasattr(getattr(self, "model", None), "vision_tower"):
            self.model.vision_tower = None
        if mode is ExitMode.RETIRE:
            self._release_streamed_sp8_prefill()
            if hasattr(self, "_retire_dp8_prefill"):
                self._retire_dp8_prefill()
            # The resident EP shard is manager-owned. Its arena stays mapped
            # through any reference drop (VMM memory is not returned by
            # dropping refs, and a captured decode graph keeps the model
            # alive), so retire it for either phase, even when the worker's
            # end-of-interval deep free already dropped self.model: drop the
            # decode graphs, unmap the arena, detach the resident layers. The
            # arena reservation and the shard record stay for the next build.
            # A no-op when nothing is attached.
            self._retire_resident_ep_decode()
            if self.model is not None and getattr(self, "_decode_tp_comm", None) is not None:
                self._bind_decode_tp_all_reduce(None)
            self._decode_kv_shard = None
            self.prefill_instance = None
            self.decode_instance = None
            self._active_phase = None
            self.model = None
            self.weight_copy_task = {}
            return
        if key.phase == "prefill":
            return
        # Worker guard at ``batchgen/batchgen`` + ``_worker.py:12076`` requires
        # a kept decode instance with resident experts before release.
        if not self.decode_experts_resident:
            raise RuntimeError(
                "decode SUSPEND needs a resident reusable decode instance; "
                "a rank without one must RETIRE"
            )
        self.release_decode_routed_experts()

    def holds_instance(self, phase: str) -> bool:
        """Return whether a resumable instance is retained for ``phase``."""
        if phase == "prefill":
            return self.prefill_instance is not None
        if phase == "decode":
            return self.decode_instance is not None
        raise ValueError(f"holds_instance: unsupported phase {phase!r}")

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        return None

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        return None

    def prefill_profile_debug_key(self):
        return "k3_prefill_profile"

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        streamed_sp8 = self.prefill_uses_streamed_sp8()
        if streamed_sp8 or enabled:
            from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
                KimiK3MXFP4ExpertWrapper,
            )
            KimiK3MXFP4ExpertWrapper.reset_prefill_profile(enabled)
            from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import (
                StreamedSP8MXFP4MoELayer,
            )
            StreamedSP8MXFP4MoELayer.reset_prefill_profile(enabled)

    def emit_prefill_profile_log(self, profile_topk, rank, local_rank, core_engine, weight_passes) -> None:
        import json

        from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
            KimiK3MXFP4ExpertWrapper,
        )
        from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import (
            StreamedSP8MXFP4MoELayer,
        )
        free_hbm, total_hbm = torch.cuda.mem_get_info(local_rank)
        logging.info(
            "[K3_PREFILL_PROFILE] %s",
            json.dumps(
                {
                    "rank": rank,
                    "hbm": {
                        "current_allocated_bytes": torch.cuda.memory_allocated(local_rank),
                        "current_reserved_bytes": torch.cuda.memory_reserved(local_rank),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(local_rank),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(local_rank),
                        "free_bytes": free_hbm,
                        "total_bytes": total_hbm,
                    },
                    "weight_stream": core_engine.get_weight_stream_profile(),
                    "weight_passes": weight_passes.totals,
                    "expert_consumer": KimiK3MXFP4ExpertWrapper.prefill_profile_snapshot(),
                    "streamed_sp8": StreamedSP8MXFP4MoELayer.prefill_profile_snapshot(),
                    "logit_topk": profile_topk,
                },
                separators=(",", ":"),
            ),
        )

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
