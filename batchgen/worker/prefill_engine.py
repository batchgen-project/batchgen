"""Prefill wave planning and lifecycle behind a worker seam.

The engine is intentionally stateless. Every operation receives declared
values and bound collaborators; the worker applies returned attribute bindings.

D7.1 converted the small pure readers and predicates: each takes a frozen
plain-value context and explicit keyword-only collaborator callables, and none
of them rebinds ``self``.  Their contexts are deliberately narrow, one per read
set, because several of these reads were ``getattr`` defaults on the worker and
a wider context would turn "absent" into an ``AttributeError`` at the
delegator.  Where two readers' read sets genuinely coincide they share one
context and the caller reaches its sibling with it directly:
:class:`PrefillPoolParallelContext` carries the one PSM handle the pool's
placement and geometry readers touch, and :class:`PoolProbeContext` carries the
rank and the adopted debug state the pooled probes read.  No converted
operation writes a worker attribute, so this stage declares no outcome; the
probe read's two writes land on the wave object its caller passed, in place.

D7.2 converted the prefix-planning operations.  Prefix-reuse and trajectory
state each have ONE owner (``PrefixReuseState``, ``TrajectoryStore``), which
these bodies reach through their context: reads go to the owner's own
attributes and the one state installation goes through
``PrefixReuseState.install_state``, exactly as the pre-move bodies did.  One of
them, the cost-profile cache, is the first worker WRITE this engine hands back:
the cache is created on first use and then added to, so the engine works on a
local copy and returns the single entry it added in
:class:`PrefixRankCostProfileCacheOutcome` for the delegator to apply in the
original create-then-populate order.  The frontier predicate reads no worker
state at all and therefore takes no context, like D7.1's two launch-value
predicates.

D7.3 converted pool construction and layout.  This is the stage with
collectives in it, and they do not move: the budget reduction
(``dist.all_reduce`` in ``_construct_prefill_pool``) and the plan-digest
comparison (``dist.all_gather`` in ``_check_pool_plan_identical``) keep their
positions and their one pre-existing condition each, the group handle, so
every rank of a serve group still issues the same collectives in the same
order.  The device synchronize that makes the free-memory read true keeps its
place in the budget measurement, and the slab generators of
``_load_materialized_segments`` are still created in group order and consumed
in lockstep, which is what drives the loader's own H2D waits.  Nothing here
shares a context: no two of the nine read sets are equal, and the index-key
carrier reads no worker state at all.  Three of them write one or two plain
worker values and hand them back in frozen outcomes
(:class:`PrefillPrefixKVBudgetOutcome`, :class:`PrefillPoolBaseOutcome`,
:class:`PrefillPoolLayoutOutcome`).

D7.4 converted wave planning and the pooled instrumentation.  It carries ONE
collective, the wave planner's budget reduction (``dist.all_reduce`` in
``_plan_prefill_pool_wave``), and it does not move: it keeps its single
enclosing condition, the group handle, it still sits between the tensor that
carries this rank's three budgets and the first read of the reduced ones, and
it still precedes the plan-digest gather one level down in
``_check_pool_plan_identical``, which now arrives as a collaborator callable.
The wave is formed against the planner's compute-token budget (design clause
C7) and that arithmetic is untouched: the chunk cap is still
``max(0, (total_pages - len(prompts)) // 2) * page_tokens``, the pool still
gets ``total_pages - scratch``, and both refusals keep their comparison
operand order.  Three of the four probe instruments SHARE
:class:`PoolProbeContext` with D7.1's pair, because their read set is exactly
its two fields; the fourth reads the parallel manager instead and takes its
own.  The one worker write of the stage is the wave epilogue clearing the
planned wave, handed back in :class:`PrefillPoolWaveFinishOutcome`.

D7.5 converted the EXECUTION paths: ``prefill``, ``_prefill_model_pass``,
``_write_prefill_tokens`` and ``_prefill_prepacked_pool``.  This is the first
prefill stage since D7.2 with NO collective, no stream and no event in any of
its bodies; what it carries instead is host synchronisation, and none of it
moves.  Both token write-backs keep the one-copy-then-read pattern -- a single
``new_tokens.cpu()`` outside the loop and ``.item()`` per row inside it -- and
the pooled driver keeps its two ``tolist()`` reads at the wave boundary, so the
file's host-sync call count is unchanged.  The stage declares NO outcome: every
attribute store in the four bodies is an in-place mutation of an object a
context carries by reference (the model wrapper's attention-2 flag, a
sequence's EOS latch, the pool's four row handles), never a worker attribute
binding.  Nothing is shared: no two of the four read sets are equal, and the
token write-back's three fields, though a strict SUBSET of both drivers' sets,
stay their own context so its delegator never resolves the model or the
weight-copy pipeline it does not touch.  The pooled driver reaches the shared
model pass as a collaborator callable, because the pass now takes a context
the driver may not build; the still-worker-shaped prepacked driver (D7.6)
builds that context at its own call site, which keeps the engine file from
naming a worker attribute it did not name before.

D7.6 converted ONE method, the unpooled prepacked driver ``prefill_prepacked``.
Its read set is wide -- eighteen worker values in
:class:`PrefillPrepackedRunContext` -- because the reads are interleaved from
the first statement to the last, so no cut through the body yields two
disjoint sets; the twenty-two worker methods it called arrive as keyword-only
collaborators and ``token_cap`` stays the delegator-resolved value it already
was. This body carries NO collective, one worker store (the family branch
clearing the model wrapper's attention-2 flag, in place on the model the
context carries, so the stage declares no outcome) and the file's only
explicit stream wait, which keeps its statement position between the
host-forward sample and the GPU-complete sample and keeps standing under no
condition. Its seven host-pulling calls keep their order and their enclosing
conditions, the debug top-k pair included: both halves stay inside the profile
arm. The transitional model-pass call D7.5 left here is finished: the pass is
a collaborator, the inline context construction is gone, and the worker's own
delegator supplies the unsharded-gather recorder -- so this body no longer
names it. ``_prefill_prepacked_pool`` keeps the pre-move spelling, the
worker's same-name delegator. Every model-specific branch is kept exactly as
it was, which is why five of the collaborators are model-named: removing them
from the worker and the engines is a separate phase with its own approved
design.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Stateless worker prefill wave planning, prefix-pool construction, "
        "prefill admission, execution, and re-entry preparation engine."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.kv_cache.host_kv_mananger_config",
        "batchgen.lifespan",
        "batchgen.native_loader",
        "batchgen.phase_lifecycle",
        "batchgen.prefill.batch_order",
        "batchgen.prefill.prepack",
        "batchgen.prefix_reuse.config",
        "batchgen.prefix_reuse.epilogue_trace",
        "batchgen.prefix_reuse.eviction",
        "batchgen.prefix_reuse.executor",
        "batchgen.prefix_reuse.executor_cost",
        "batchgen.prefix_reuse.kernel_dump",
        "batchgen.prefix_reuse.levels",
        "batchgen.prefix_reuse.materialization",
        "batchgen.prefix_reuse.offload_check",
        "batchgen.prefix_reuse.pool",
        "batchgen.prefix_reuse.pool_materialize",
        "batchgen.prefix_reuse.prefill",
        "batchgen.prefix_reuse.probe_guard",
        "batchgen.prefix_reuse.trajectory_restore",
        "batchgen.prefix_reuse.wave_plan",
        "batchgen.prefix_reuse.wave_runtime",
        "batchgen.query_book",
        "batchgen.sequence",
        "batchgen.worker.decode_engine",
        "batchgen.worker.prefill",
    ),
    "reads": (
        "attn_wrapper_base_cls.current_phase_state",
        "aux_geometry.k_head_dim",
        "aux_geometry.kv_dtype",
        "block_residual.shape",
        "candidate.node_id",
        "candidate.uuid",
        "core_engine.host_paged_kv_worker_view",
        "core_engine.host_paged_kv_worker_view.get_stats",
        "core_engine.replica_cross_enable",
        "core_engine.reset_prefill_buffer",
        "core_engine.reset_weight_stream_profile",
        "core_engine.set_weight_copy_queue",
        "core_engine.start_h2d_worker",
        "core_engine.stop_h2d_worker",
        "cross_transport.install_plan",
        "cross_transport.plan",
        "cross_transport.start",
        "cross_transport.stop",
        "ctx._phase_prefill_debug",
        "ctx._phase_prefill_debug.get",
        "ctx._prefill_global_passes",
        "ctx._prefill_pool_base",
        "ctx._prefill_pool_layout_cache",
        "ctx._prefill_pool_page_budget",
        "ctx._prefill_pool_wave",
        "ctx._prefill_pool_wave.chain_host_pages",
        "ctx._prefill_pool_wave.chains",
        "ctx._prefill_pool_wave.computed_segments",
        "ctx._prefill_pool_wave.executor",
        "ctx._prefill_pool_wave.global_ids",
        "ctx._prefill_pool_wave.materialized",
        "ctx._prefill_pool_wave.page_tokens",
        "ctx._prefill_pool_wave.plan",
        "ctx._prefill_pool_wave.pool",
        "ctx._prefill_pool_wave.row_host_targets",
        "ctx._prefill_pool_wave.segment_sids",
        "ctx._prefill_pool_wave.uuids",
        "ctx._prefill_prefix_kv_budget_bytes",
        "ctx._prefix_integrity",
        "ctx._prefix_rank_cost_profiles",
        "ctx._weight_passes",
        "ctx.core_engine",
        "ctx.enable_prefix_cache",
        "ctx.enable_prepack",
        "ctx.engine_config",
        "ctx.engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes",
        "ctx.huggingface_ckpt_name",
        "ctx.local_rank",
        "ctx.local_to_uuid",
        "ctx.model",
        "ctx.model.model.layers[].self_attn",
        "ctx.model_name",
        "ctx.parallel_manager",
        "ctx.pool",
        "ctx.pool.get_sequence().advance_one_token",
        "ctx.pool.get_sequence().global_idx",
        "ctx.pool.get_sequence().prompt_length",
        "ctx.pool.get_sequence().uuid",
        "ctx.prefix",
        "ctx.prefix_cache_debug_stats",
        "ctx.prefix_coordinator",
        "ctx.prefix_runtime",
        "ctx.prefix_runtime.group_specs[].semantic",
        "ctx.prefix_runtime.max_nodes",
        "ctx.prefix_runtime.namespace_digest",
        "ctx.prefix_runtime.publish_boundary_tokens",
        "ctx.rank",
        "ctx.torch_device",
        "ctx.traj",
        "ctx.traj.trajectory_restorer.decline",
        "ctx.traj.trajectory_session_groups.resolve",
        "ctx.world_size",
        "drops.get",
        "geometry.k_head_dim",
        "geometry.num_k_heads",
        "geometry.num_layers",
        "global_batch.get_sequence",
        "global_batch.get_sequence().current_context_length",
        "global_batch.get_sequence().decoded_length",
        "global_batch.get_sequence().gpu_pages_allocated",
        "global_batch.get_sequence().had_initial_gpu_reservation",
        "global_batch.get_sequence().kv_token_budget",
        "global_batch.get_sequence().log_event",
        "global_batch.get_sequence().max_decode_length",
        "global_batch.get_sequence().original_max_decode_length",
        "global_batch.get_sequence().original_prompt_length",
        "global_batch.get_sequence().prompt_length",
        "global_batch.get_sequence().rebase_decoded_length",
        "global_batch.get_sequence().status",
        "global_batch.get_sequence().total_decoded_before_eviction",
        "global_batch.get_sequence().uuid",
        "global_batch.get_sequences_by_status",
        "global_batch.has_in_decode",
        "global_batch.has_on_hold",
        "global_batch.has_prefilled",
        "input_ids.numel",
        "new_tokens.cpu",
        "new_tokens.shape",
        "parallel_manager.admit",
        "parallel_manager.cross_seam_enabled",
        "parallel_manager.prefill_uses_resident_ep",
        "parallel_manager.prefill_uses_streamed_sp8",
        "parallel_manager.prepare_resident_ep_prefill_output",
        "parallel_manager.reset_prefill_profile",
        "phase_state.bind_prepack",
        "phase_state.bind_step",
        "plan.chunks",
        "plan.chunks[].items",
        "plan.chunks[].items[].item",
        "plan.chunks[].items[].kind",
        "plan.chunks[].items[].prefix_segments",
        "plan.chunks[].items[].ref",
        "plan.chunks[].items[].token_end",
        "plan.chunks[].items[].token_start",
        "plan.chunks[].release_after",
        "plan.segments",
        "prefix.prefix_sequence_states",
        "prefix_cache_coordinator.count_releasable_pages",
        "prefix_cache_runtime_config.group_specs",
        "prefix_cache_runtime_config.max_nodes",
        "prefix_cache_runtime_config.namespace_digest",
        "prefix_states.get",
        "rank_ctx.node_of",
        "rows.materialized",
        "rows.materialized[].pages",
        "rows.materialized[].segment_id",
        "rows.materialized[].slots",
        "rows.materialized[].tokens",
        "seq.decode_dp_group",
        "seq.prompt_length",
        "seqs[].global_idx",
        "seqs[].prompt_length",
        "traj.reset_pass_mirror",
        "traj.trajectory_book",
        "uuid_to_local_map.get",
        "wave.global_ids",
        "wave.materialized",
        "wave.page_tokens",
        "wave.plan",
        "wave.pool",
        "wave.probe_debug",
        "wave.probe_debug_read",
        "wave.prompts",
        "wave.scratch_pages",
        "wave.segment_host_pages",
        "wave.total_pages",
        "wave.uuids",
        "weight_copy_task.values",
        "weight_passes.close",
    ),
    "writes": (
        "prefix_states[]",
        "wave.executor",
        "wave.pool",
        "wave.probe_debug",
        "wave.probe_debug_read",
    ),
    "writes_via_local": (
        "ctx._prefill_pool_wave.pool.indexer",
        "ctx._prefill_pool_wave.pool.k",
        "ctx._prefill_pool_wave.pool.kernel_dump",
        "ctx._prefill_pool_wave.pool.v",
        "ctx.pool.get_sequence().eos_reached",
        "global_batch.get_sequence()._rep_detected",
        "global_batch.get_sequence().eos_reached",
        "global_batch.get_sequence().evicted_token_ids",
        "global_batch.get_sequence().max_decode_length",
        "global_batch.get_sequence().reentry_decoded_baseline",
    ),
    "mutates": (),
    "orderings": (
        "pool construction and wave planning keep their group-gated dist.all_reduce budget reductions before any rank reads the reduced budgets or runs the dist.all_gather plan-digest comparison.",
        "the device synchronize for free-memory measurement precedes budget reduction, and materialized segment slab generators are constructed in group order and consumed in lockstep to drive H2D waits.",
        "token write-back copies new_tokens to CPU once outside the sequence loop before per-row .item() reads, and prepacked prefill keeps its explicit stream wait between the host-forward and GPU-complete samples.",
        "re-entry preparation runs all-ranks scalar metadata updates (rebase_decoded_length, reentry_decoded_baseline, max_decode_length, eos_reached/_rep_detected resets) before trajectory validation, decode DP group reassignment, local QueryBook binding, and the all-ranks mirror_group_host_kv gather.",
    ),
}

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, NamedTuple, Optional, Protocol, Tuple

import torch
import torch.distributed as dist
from tqdm import tqdm

from batchgen.prefill.batch_order import (
    build_prefill_sequence_spans,
    prefill_sequence_spans_to_cu_seqlens,
    prefill_sequence_spans_to_global_seq_ids,
)
from batchgen.prefill.prepack import (
    build_prefill_micro_batches,
    get_prepack_stats,
    prepack_sequences,
)
from batchgen.lifespan import SeqEvent
native_core_engine = None
from batchgen.phase_lifecycle import AdmitContext
from batchgen.query_book import (
    QueryBookPoolCapacityError,
    refresh_query_book_entry,
)
from batchgen.sequence import SequenceStatus
from batchgen.worker.decode_engine import BATCHGEN_CB_DEBUG
from batchgen.worker.prefill import (
    PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PrefillAdmissionStalled,
    PrefillAdmissionStateDivergence,
    PrefillScheduler,
    PrefillWaveCapRecord,
    prefill_reclaim_target_pages,
    record_prefill_binding_cap,
)


def _reentry_history_length(
    prompt_length: int, original_prompt_length: int, original_max_decode_length: int,
) -> int:
    """Tokens a re-entering sequence already decoded, capped by its own budget.

    The reconstructed prompt carries the whole history, so the history length is
    prompt_length - original_prompt_length. Cap it by the request's absolute
    decode budget, which also bounds its decoded_tokens row (admission grows the
    pool to every request's max_decode_length). The worker-wide
    max_decoding_length must not be used: in pool mode it is the budget of the
    first batch the server saw and can be smaller than a later request's history.
    """
    return max(0, min(prompt_length - original_prompt_length, original_max_decode_length))


# Server debug-state keys of the pooled-prefill DIAGNOSTIC probes.
# Spelled out here, instead of imported from the four probe modules, so that
# deciding "is any probe armed on this prefill" is a membership test on a dict
# the engine already holds: a production prefill must not import a probe module
# or build a merged debug dict to be told that nothing is armed.
# ``tests/unit/test_pool_probe_debug_seam.py`` pins these against the modules'
# own constants, so the duplication cannot drift.
_EPILOGUE_TRACE_DEBUG_FLAG = "prefix_pool_epilogue_trace"
_EPILOGUE_TRACE_PROBE_TOKEN_FLAG = "prefix_pool_epilogue_probe_token"
_POOL_OFFLOAD_CHECK_DEBUG_FLAG = "prefix_pool_offload_check"
_POOL_KERNEL_DUMP_DEBUG_FLAG = "prefix_pool_dump_kernel_args"
_POOL_KERNEL_DUMP_DIR_FLAG = "prefix_pool_dump_dir"
_POOL_PAD_POISON_DEBUG_FLAG = "prefix_pool_pad_poison"
_POOL_PROBE_DEBUG_KEYS = (
    _EPILOGUE_TRACE_DEBUG_FLAG,
    _EPILOGUE_TRACE_PROBE_TOKEN_FLAG,
    _POOL_OFFLOAD_CHECK_DEBUG_FLAG,
    _POOL_KERNEL_DUMP_DEBUG_FLAG,
    _POOL_KERNEL_DUMP_DIR_FLAG,
    _POOL_PAD_POISON_DEBUG_FLAG,
)


# D7.1: the frozen value contexts of this engine's pure readers and predicates.
# One context per read set, named after the worker attributes it snapshots, and
# collaborators are never fields -- they arrive as keyword-only callables.


@dataclass(frozen=True)
class PrefillPoolParallelContext:
    """The ONE PSM handle the pool's placement and geometry readers touch.

    Shared by four readers because their read set is exactly this object: the
    group-safety declaration, the pool's process group, the PSM's pool layout
    override and the page dims that resolve through that override. The page
    dims therefore call the layout reader with THIS context instead of going
    back out through a worker delegator that would add nothing.
    """

    parallel_manager: object


@dataclass(frozen=True)
class PrefillPrefixPoolEnabledContext:
    """What deciding "is the in-wave prefix pool on" reads.

    Deliberately narrower than a prefill phase context: ``_prefix_integrity``
    is a diagnostic latch the pre-move body read with a ``getattr`` default, so
    the delegator keeps that default and a worker that never set it still
    answers False instead of raising.
    """

    parallel_manager: object
    engine_config: object
    enable_prefix_cache: bool
    prefix_runtime: object
    # ``False`` is the pre-move ``getattr`` default: the integrity check is off
    # unless a launch armed it.
    _prefix_integrity: bool


@dataclass(frozen=True)
class PrefillPoolPageBytesContext:
    """The page-byte arithmetic's two deployment reads.

    The layout and the page dims it also needs are sibling operations with
    their own contexts, so they arrive as collaborator callables -- the same
    worker delegators the pre-move body called.
    """

    prefix_runtime: object
    huggingface_ckpt_name: str


@dataclass(frozen=True)
class PrefillPoolStateSlotsContext:
    """The trajectory store the free recurrent-state slot count reads."""

    traj: object


@dataclass(frozen=True)
class PoolSegmentSidContext:
    """The prefix-reuse state that owns the pooled-segment sequence ids."""

    prefix: object


@dataclass(frozen=True)
class PrefillPoolWaveContext:
    """The planned wave, or ``None`` when no wave is in flight.

    ``None`` is the pre-move read's own "nothing planned" case, which the
    segment host-page count answers with zero.
    """

    _prefill_pool_wave: object


@dataclass(frozen=True)
class PrefillModelPassCountContext:
    """What counting this prefill's model forwards reads.

    The micro-batch planner is a sibling with a different read set (and its own
    delegator-resolved cap), so it arrives as a collaborator callable.
    """

    _prefill_pool_wave: object
    enable_prepack: bool
    engine_config: object
    pool: object
    local_to_uuid: object
    prefix: object


@dataclass(frozen=True)
class PoolProbeContext:
    """The rank and the debug state the pooled probes were armed through.

    Shared by the probe read and the pad-poison predicate, whose read sets
    coincide on exactly these two, so the predicate calls the read with THIS
    context. The three probe recorders read the same two.
    """

    rank: int
    _phase_prefill_debug: object


# D7.2: the prefix-planning contexts. Each is narrow, one per read set: the
# three bodies that read owned state read overlapping but DIFFERENT sets, and a
# shared wider context would make the delegator resolve an attribute its
# operation never reads. A skipped write is distinct from writing ``None``,
# which is a legal cost profile, so the cache outcome needs its own sentinel.
PREFILL_UNCHANGED = object()


@dataclass(frozen=True)
class PrefixRankCostProfileContext:
    """The deployment identity the packer's cost-profile lookup resolves from.

    ``_prefix_rank_cost_profiles`` is the cache itself, by value: ``None`` is
    the pre-move ``hasattr`` miss, i.e. this process has resolved neither arm
    yet. The engine does NOT write it -- see
    :class:`PrefixRankCostProfileCacheOutcome`.
    """

    rank: int
    world_size: int
    model_name: object
    _prefix_rank_cost_profiles: object


@dataclass(frozen=True)
class PrefixRankCostProfileCacheOutcome:
    """The ONE entry the cost-profile lookup adds to its cache.

    The pre-move body CREATED the cache on first use and then ADDED one entry
    to it, keyed by the A/B arm, so an outcome carrying the container would
    drop whatever the other arm resolved earlier in the same process -- and
    passing the container in to be mutated is not available either, because
    this body neither drains nor clears it. The field therefore carries the
    ``(key, profile)`` pair the write added, and the delegator keeps the
    original create-then-populate statements in their order. A cache hit adds
    nothing and leaves the field at the sentinel, which ``None`` could not
    stand for: ``None`` is a valid profile (the token-balance arm).
    """

    cache_entry: object = PREFILL_UNCHANGED


@dataclass(frozen=True)
class MaterializedPrefixHitsContext:
    """What deriving this wave's trajectory re-entries reads.

    Both owned stores appear, and both are read-only here: the mirrored
    session index and the live attachments belong to ``TrajectoryStore``, the
    per-sequence prefix states to ``PrefixReuseState``. Deliberately narrower
    than a prefill phase context, and not shared with the settle operation
    below, which reads neither the namespace digest nor the runtime config.
    """

    rank: int
    prefix_runtime: object
    traj: object
    prefix: object


@dataclass(frozen=True)
class PrefixLookupReplacementContext:
    """What releasing this wave's cross-wave lookup hits reads.

    Its own context: the coordinator is the only holder of a lookup
    attachment, and no other converted body in this stage touches it. The new
    state goes in through ``PrefixReuseState.install_state``, the owner's own
    method, which is what the pre-move body called.
    """

    rank: int
    prefix_coordinator: object
    prefix: object


@dataclass(frozen=True)
class TrajectoryRestoreSettleContext:
    """What declining the plan's unrestored attachments reads.

    Its own context rather than the hits context above: this body reads the
    two owned stores and the rank, and a context that also carried the prefix
    runtime config would make the delegator resolve an attribute this
    operation never reads.
    """

    rank: int
    traj: object
    prefix: object


# D7.3: the pool construction and layout contexts. No two of these nine read
# sets are equal, so nothing is shared in this stage; the index-key carrier
# reads no worker state at all and therefore takes no context, like D7.1's two
# launch-value predicates and D7.2's frontier predicate. Three of the nine
# write a worker attribute and declare an outcome for it, seeded with
# ``PREFILL_UNCHANGED`` above wherever a path writes nothing.


@dataclass(frozen=True)
class PrefillPrefixKVBudgetContext:
    """What measuring the prefill-phase prefix KV budget reads.

    Both budgets appear by value because the measurement compares each new
    number against the one it replaces before it logs; the writes themselves
    travel back in :class:`PrefillPrefixKVBudgetOutcome`. The worker binds
    both in ``__init__`` (to ``None``), so neither is a presence-guarded read,
    and ``None`` is the live "no budget yet" value rather than an absence.
    """

    rank: int
    local_rank: int
    torch_device: object
    engine_config: object
    _prefill_prefix_kv_budget_bytes: object
    _prefill_pool_page_budget: object


@dataclass(frozen=True)
class PrefillPrefixKVBudgetOutcome:
    """The two budgets the measurement rebinds.

    Plain values, not containers, so each field carries the new number
    directly. The page budget is rebound only past the pool gate, so its field
    stays at the sentinel on the early exit a model without a pool workspace
    takes -- ``None`` could not stand for that, because ``None`` is the value
    the KV budget itself takes when no workspace is set.
    """

    _prefill_prefix_kv_budget_bytes: object = PREFILL_UNCHANGED
    _prefill_pool_page_budget: object = PREFILL_UNCHANGED


@dataclass(frozen=True)
class PrefillPoolConstructionContext:
    """What building the planned wave's pool and executor reads.

    Its own context, not the budget context above: the construction resolves
    the pool geometry from the checkpoint name and never reads the batching
    config, and the measurement reads the config and never the checkpoint
    name. The page budget is read ONCE at the top, before the group reduction,
    exactly where the pre-move body read it.
    """

    rank: int
    local_rank: int
    torch_device: object
    huggingface_ckpt_name: str
    _prefill_pool_page_budget: object


@dataclass(frozen=True)
class PrefillPoolBaseOutcome:
    """The device-memory baseline the construction stamps for the wave.

    One plain tuple, written on the single path that returns; every earlier
    exit of that body raises.
    """

    _prefill_pool_base: object = PREFILL_UNCHANGED


@dataclass(frozen=True)
class PoolPlanIdentityContext:
    """The rank identity the plan-digest comparison is made on.

    Exactly two fields: the digest tensor is built on this rank's device and a
    divergence is named with this rank's id. The process group and the group
    width arrive as arguments, as they did before.
    """

    rank: int
    torch_device: object


@dataclass(frozen=True)
class PrefillPoolLayoutContext:
    """What resolving this model's prefill pool row layout reads.

    ``_prefill_pool_layout_cache`` is why this context is NOT shared with the
    index-key layer walk below, whose read set is the model alone: the
    pre-move body read the cache with a ``getattr`` default (the attribute
    does not exist until a prefill measured the layout), so the delegator
    keeps that default and a worker that never measured still reaches the
    "requested before the first prefill" refusal instead of an
    ``AttributeError``.
    """

    model: object
    # ``None`` is the pre-move ``getattr`` default: no prefill has measured
    # this model's pool layout yet.
    _prefill_pool_layout_cache: object


@dataclass(frozen=True)
class PrefillPoolLayoutOutcome:
    """The layout the DSA walk caches for the decode-phase planner.

    The two early exits write nothing and leave the field at the sentinel;
    ``None`` could not stand for that either, because ``None`` is exactly the
    "nothing cached yet" value the context carries in.
    """

    _prefill_pool_layout_cache: object = PREFILL_UNCHANGED


@dataclass(frozen=True)
class PrefillPoolHostPageContext:
    """What allocating the wave's segment Host pages reads.

    The planned wave and the prefix-reuse owner, which this body reaches only
    through the owner's own methods (``install_state``,
    ``add_pool_member_refs``). Deliberately NOT
    :class:`PrefillPoolWaveContext`: that one's read set is the wave alone,
    and widening it would make the segment-page count's delegator resolve the
    prefix owner, which that reader never touches.
    """

    _prefill_pool_wave: object
    prefix: object


@dataclass(frozen=True)
class MaterializedSegmentStagingContext:
    """What building this wave's load staging reads.

    The checkpoint name both geometries resolve from, the device the staging
    buffers are allocated on, and the rank the staging line names.
    """

    rank: int
    torch_device: object
    huggingface_ckpt_name: str


@dataclass(frozen=True)
class MaterializedIndexKeyLayersContext:
    """The model whose layer stack the index-key walk orders.

    The model alone, read plainly: this walk runs inside a chunk load, where
    the model is resident by construction.
    """

    model: object


@dataclass(frozen=True)
class MaterializedSegmentLoadContext:
    """The rank id every refusal of the chunk load names."""

    rank: int


# D7.4: the wave planning and instrumentation contexts. Three new narrow ones
# and ONE reuse: the three probe recorders read exactly the rank plus the
# adopted probe state, which is :class:`PoolProbeContext`'s declared set, so
# they take it and reach the probe read with it directly -- the coincidence
# D7.1 already named when it wrote that class. The fourth instrument, the
# hand-written gather record, does NOT share it: it reads the rank and the
# parallel manager and never the probe state, so sharing would make three
# recorder delegators resolve a manager they never touch. The stage declares
# ONE outcome, for the single worker attribute the wave epilogue rebinds.


@dataclass(frozen=True)
class PrefillMicroBatchPlanContext:
    """What planning this rank's prepacked forwards reads.

    The PSM, whose streamed-SP8 declaration decides the single-sequence arm,
    and the prefill-phase prefix KV budget that bounds the transient
    full-length KV of a prefix-hit micro-batch. Deliberately NOT
    :class:`PrefillPoolParallelContext`, whose read set is the PSM alone:
    widening that one would make the four pool-geometry readers' delegators
    resolve a budget none of them reads. The worker binds the budget in
    ``__init__`` (to ``None``), so this is a plain read and ``None`` is the
    live "no budget measured yet" value, which the body refuses by name.
    """

    parallel_manager: object
    _prefill_prefix_kv_budget_bytes: object


@dataclass(frozen=True)
class PrefillPoolWavePlanContext:
    """What planning this rank's in-wave prefix sharing reads.

    Its own context: the budget it reads is the pool PAGE budget (the
    construction context's field of the same name, resolved from the same
    worker attribute), while the geometry it builds comes from the checkpoint
    name and the page tokens of the prefix runtime config -- no other
    converted read set in this engine is this union. The planned wave is NOT
    a field: this body is what PRODUCES it, and the worker's caller binds the
    attribute from the return value.
    """

    rank: int
    torch_device: object
    parallel_manager: object
    huggingface_ckpt_name: str
    pool: object
    prefix_runtime: object
    _prefill_pool_page_budget: object


@dataclass(frozen=True)
class UnshardedEpilogueGatherContext:
    """What the hand-written "no sharded gather" record is checked against.

    The manager, because ``record_unsharded_gather`` asserts the branch's
    premise against it rather than taking the branch's word, and the rank the
    probe guard names. Not :class:`PoolProbeContext`: this operation never
    reads the probe state -- its caller already holds the tracer.
    """

    rank: int
    parallel_manager: object


@dataclass(frozen=True)
class PrefillPoolWaveFinishContext:
    """What publishing the finished wave's segments reads.

    The wave to publish, the sequence pool its members are looked up in, and
    the three owners the publication goes through: the prefix-cache
    coordinator, the prefix-reuse state that records the commit handles and
    the runtime config the publication is parameterized by. Not
    :class:`PrefillPoolHostPageContext` (wave + prefix owner): this body also
    reads the pool, the coordinator and the runtime config.
    """

    _prefill_pool_wave: object
    pool: object
    prefix_runtime: object
    prefix_coordinator: object
    prefix: object


@dataclass(frozen=True)
class PrefillPoolWaveFinishOutcome:
    """The wave handle the epilogue clears.

    One plain value, never a container. The pre-move body cleared it twice --
    once before the publication and once in the ``finally`` that covers it --
    and both statements set the same value, so the outcome carries that value
    and the delegator applies it after the engine returns. The sentinel is
    what the "no wave in flight" early exit leaves behind, and ``None`` could
    not stand for that: ``None`` is exactly what the two writes assign.
    """

    _prefill_pool_wave: object = PREFILL_UNCHANGED


# D7.5: the execution paths. Four contexts, one per body, and NO outcome. The
# only attribute stores these bodies make are in-place mutations of objects a
# context carries by reference -- the model wrapper's attention-2 flag, a
# sequence's EOS latch and the pool's four row handles -- so nothing travels
# back. Nothing is shared either: no two of the four read sets are EQUAL, which
# is the only ground a share stands on. The token write-back is the tempting
# one, because its three fields are a strict subset of both drivers' sets, and
# it is refused: sharing a driver's context would make the write-back's
# delegator resolve the model, the model config, the launch device and the
# weight-copy pipeline on a call that only turns sampled rows into sequence
# state.


@dataclass(frozen=True)
class PrefillBatchForwardContext:
    """What the padded (non-prepacked) prefill forward reads.

    The launch identity and device, the model it calls and the model config
    whose ``model_type`` the family branch tests, the micro-batch size from the
    engine config, the sequence pool and its local->uuid map, and the
    weight-copy pipeline whose scope the whole forward runs inside. The family
    branch itself is NOT resolved here: removing model-specific branches from
    the worker and the engines is Phase E2's, so the name reader arrives as one
    more collaborator and the branch is kept exactly as it was.
    """

    rank: int
    torch_device: object
    model: object
    engine_config: object
    pool: object
    local_to_uuid: object
    _weight_passes: object


@dataclass(frozen=True)
class PrefillModelPassContext:
    """What the ONE prefill model loop reads.

    The model wrapper it drives (embedding, decoder layers, depth mix, norm,
    lm_head) and the parallel manager whose optional row-shard gather decides
    the epilogue arm. Nothing else: this pass owns everything between the bound
    state and the logits, and the drivers keep their own batch assembly, token
    selection, trace emission and metrics. Neither
    :class:`PrefillPoolLayoutContext` (cache + model) nor
    :class:`MaterializedIndexKeyLayersContext` (the model alone) is this read
    set, and the gather declaration is read here and in no other converted
    body.
    """

    model: object
    parallel_manager: object


@dataclass(frozen=True)
class PrefillTokenWritebackContext:
    """What storing each sequence's first generated token reads.

    The rank the refusal names, the sequence pool and its local->uuid map. Its
    OWN context although these three are a subset of both drivers': this is the
    one operation both prefill drivers end on, and a shared driver context
    would make it resolve the model and the weight-copy pipeline it never
    touches. The trajectory append and the EOS test are the worker's own
    methods, so they arrive as collaborators, exactly as the pre-move body
    called them.
    """

    rank: int
    pool: object
    local_to_uuid: object


@dataclass(frozen=True)
class PrefillPoolWaveRunContext:
    """What running a planned pooled wave reads.

    The three rank identities (the refusals and the metrics line name the rank,
    the memory probes read the local rank, the metrics line reports the world
    size), the workspace bound from the engine config, the sequence pool and
    its local->uuid map, the parallel manager whose pool layout places the
    engine layers' rows, the weight-copy pipeline each chunk steps, the planned
    wave this body executes and the memory baseline the construction recorded.
    Not :class:`PrefillPoolWavePlanContext`: that one reads the checkpoint name,
    the device and the prefix runtime config, and never the memory baseline or
    the weight passes.
    """

    rank: int
    local_rank: int
    world_size: int
    engine_config: object
    pool: object
    local_to_uuid: object
    parallel_manager: object
    _weight_passes: object
    _prefill_pool_wave: object
    _prefill_pool_base: object


@dataclass(frozen=True)
class PrefillPrepackedRunContext:
    """What the UNPOOLED prepacked prefill driver reads.

    One context, not two, and measured rather than assumed: the driver's reads
    are interleaved end to end, so no cut through it yields two disjoint read
    sets. The launch identity and device (``rank`` in nine places, from the
    prepack statistics line to the metrics record; ``world_size`` in the
    metrics record; ``torch_device`` for the prepacker, the position ids, the
    pinned H2D, the offload retirements and the stream wait), the model it
    drives and the model config whose ``model_type`` the family branch tests,
    the engine config the prepack row capacity comes from, the sequence pool
    and its local->uuid map, the parallel strategy manager the resident-EP
    arms ask twice, the core engine whose host KV worker view the prefix
    materialization writes through, the prefix-reuse owner, the prefix cache
    coordinator, its runtime config (raw page tokens and host page bytes) and
    its debug-stats flag, the weight-copy pipeline the whole forward runs
    inside, the planned pooled wave whose presence hands the batch to the
    pooled driver, the aligned global pass count a resident-EP prefill checks
    its plan against, and the prefill phase's adopted debug state.

    ``_prefill_global_passes`` is the one field the pre-move body read through
    a PRESENCE guard (``getattr(self, "_prefill_global_passes", None)``): it is
    bound only by the pass alignment that precedes a resident-EP prefill. A
    frozen context always carries the field, so this body spells it as a plain
    read and the delegator resolves it with the same ``getattr`` default -- the
    D6.5 lesson, kept at the delegator instead of turning "absent" into an
    ``AttributeError``.

    Not :class:`PrefillPoolWaveRunContext`, whose own set it is neither a
    subset nor a superset of: the pooled driver reads the local rank and the
    memory baseline, which this driver never touches, and never the model, the
    model config, the prefix owner, the core engine, the coordinator, the
    runtime config, the debug-stats flag, the pass count or the debug state.
    Not :class:`PrefillBatchForwardContext` either: that one is a strict
    subset, and sharing it as the union would be this context, i.e. no share
    at all.
    """

    rank: int
    world_size: int
    torch_device: object
    engine_config: object
    pool: object
    local_to_uuid: object
    parallel_manager: object
    core_engine: object
    prefix: object
    prefix_coordinator: object
    prefix_runtime: object
    prefix_cache_debug_stats: object
    _weight_passes: object
    _prefill_pool_wave: object
    _prefill_global_passes: object
    _phase_prefill_debug: object

    _FIELD_ATTRS = (
        ("rank", "rank"),
        ("world_size", "world_size"),
        ("torch_device", "torch_device"),
        ("engine_config", "engine_config"),
        ("pool", "global_batch"),
        ("local_to_uuid", "_local_to_uuid_map"),
        ("parallel_manager", "parallel_manager"),
        ("core_engine", "core_engine"),
        ("prefix", "_prefix"),
        ("prefix_coordinator", "prefix_cache_coordinator"),
        ("prefix_runtime", "prefix_cache_runtime_config"),
        ("prefix_cache_debug_stats", "prefix_cache_debug_stats"),
        ("_weight_passes", "_weight_passes"),
        ("_prefill_pool_wave", "_prefill_pool_wave"),
        ("_phase_prefill_debug", "_phase_prefill_debug"),
    )
    _COLLABORATORS = (
        "_bind_prefill_host_views",
        "_prefill_prepacked_pool",
        "_prepare_model_attention_for_phase",
        "_trajectory_tokens",
        "_plan_prefill_micro_batches",
        "_debug_flag_enabled",
        "_prefill_profile_debug_key",
        "_prefill_lmhead_fp32_debug_key",
        "feed_watchdog",
        "_sync_prefill_moe_rank_counts",
        "_prefix_materialization_kv_config",
        "_new_prefill_temporary_gpu_kv_manager",
        "_install_prefill_prepack_metadata",
        "_prefill_model_pass",
        "_retire_prefill_pending_offloads",
        "_close_prefix_materialization",
        "_clear_prefill_prefix_materialization",
        "_emit_prefill_profile_log",
        "_reset_prefill_prepack_metadata",
        "_log_prefill_timing",
        "_write_prefill_tokens",
    )


class PrefillModelStateBinder(Protocol):
    """Model-state seam the prefill forwards drive (S5b; the worker implements it).

    Every model-wrapper class-state statement of the moved prefill bodies lives
    behind one of these private worker methods, one method per contiguous run
    of the original body, so this module never names a model wrapper.  The
    moved bodies reach them through the rebound ``self`` (= the worker).
    """

    def _bind_prefill_host_views(self) -> None: ...
    def _bind_prefill_pool_segments(self, wave) -> None: ...
    def _bind_prefill_pool_layer_state(self, wave, pool_layout) -> None: ...
    def _install_prefill_pool_rows(self, rows, host_ids, host_starts) -> None: ...
    def _drop_prefill_pool_offload_recorder(self) -> None: ...
    def _unbind_prefill_pool_segments(self) -> None: ...
    def _bind_prefill_step_metadata(self, attention_mask) -> None: ...
    def _bind_prefill_step_batch(self, cur_batch_local) -> None: ...

    def _install_prefill_prepack_metadata(
        self,
        batch_cu_seqlens,
        batch_max_seqlen,
        batch_num_seqs,
        batch_seq_lengths,
        batch_position_ids_flat,
        batch_spans,
        prefix_materialization,
        batch_full_seq_lengths,
        batch_compute_cached,
        batch_attached_tokens,
    ) -> None: ...

    def _retire_prefill_pending_offloads(self, device, reason): ...
    def _clear_prefill_prefix_materialization(self) -> None: ...
    def _reset_prefill_prepack_metadata(self) -> None: ...
    def _verify_prefill_pool_offload_bytes(self) -> None: ...
    def _materialized_pool_layers(self): ...


_UNSET = object()

PREPARE_DATA_ATTRS = (
    "core_engine",
    "enable_host_kv_eviction",
    "enable_prefix_cache",
    "global_batch",
    "local_rank",
    "prefix_cache_coordinator",
    "prefix_cache_debug_stats",
    "prefix_cache_runtime_config",
    "rank",
    "rank_ctx",
    "torch_device",
    "world_size",
    "prefill_binding_cap_counts",
)

PREPARE_CALLABLE_ATTRS = (
    "assign_decode_dp_groups",
    "check_decode_dp_group_plan_identical",
    "describe_prefill_admission_blockers",
    "emit_prefix_cache_metric",
    "get_effective_chunk_size",
    "get_host_kv_free_pages",
    "get_host_kv_total_pages",
    "get_num_nodes",
    "host_views_by_group",
    "make_prefill_selection_request",
    "prefill_candidate_digest",
    "prefill_prefix_pool_enabled",
    "prefill_prefix_pressure",
    "prefill_sequence_limits",
    "prefix_host_resource_fields",
    "reject_unsatisfiable_prefill_requests",
    "trajectory_frontier_eviction_hook",
    "trajectory_tokens",
)


class PrepareOutcome(NamedTuple):
    """Worker attribute bindings to apply only after successful preparation."""

    admission_state: object = _UNSET
    admission_selection: object = _UNSET
    admission_totals: object = _UNSET
    admission_live: object = _UNSET
    reservation_outcome: object = _UNSET
    wave_ordinal: object = _UNSET


class PrefillEngine:
    """Stateless prefill engine; the worker owns all mutable state.

    S5a moved the wave planning/epilogue bodies here; S5b moved the prefill
    forwards (``prefill``, ``prefill_prepacked``, ``_prefill_prepacked_pool``,
    ``_write_prefill_tokens``), whose model state goes through
    :class:`PrefillModelStateBinder`.
    """

    def _plan_prefill_micro_batches(
        self, ctx: PrefillMicroBatchPlanContext,
        seq_lengths: List[int],
        full_seq_lengths: List[int],
        compute_cached_tokens: List[int],
        *,
        token_cap: int,
        attn_group_size: int,
        _prefix_materialization_kv_config: Callable,
    ) -> Tuple[List[Tuple[int, int]], int, bool]:
        """Build the one authoritative prepacked-forward plan for local rows.

        ``seq_lengths`` are the computed (suffix) lengths the forward packs;
        ``full_seq_lengths`` the prompt lengths. A micro-batch holding a
        prefix hit materializes temporary GPU KV for every member's full
        length, so its pages are capped by the prefill-phase prefix KV budget
        (``_measure_prefill_prefix_kv_budget``) and the micro-batch splits
        until the transient fits.

        Nothing is written here, so this operation declares no outcome, and
        the temporary-KV config builder is the worker's own method of that
        name -- it resolves the Host geometry from the checkpoint, a read this
        context does not carry -- so it arrives as a collaborator callable.
        """
        # token_cap: the server mode's one prefill cap, resolved by the
        # worker's delegator and handed over explicitly.
        use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"
        single_sequence_only = (
            token_cap > 0
            and max(seq_lengths) > token_cap
            and hasattr(ctx.parallel_manager, "prefill_uses_streamed_sp8")
            and ctx.parallel_manager.prefill_uses_streamed_sp8()
        )
        prefix_hits = [int(tokens) > 0 for tokens in compute_cached_tokens]
        kv_pages = [0] * len(prefix_hits)
        kv_page_cap = 0
        if any(prefix_hits):
            from batchgen.prefix_reuse.materialization import (
                gpu_kv_page_bytes,
                temporary_kv_pages,
            )

            budget = ctx._prefill_prefix_kv_budget_bytes
            if budget is None:
                raise RuntimeError(
                    "prefix-hit prefill has no prefill-phase prefix KV budget: "
                    "the model planner sets no prefill_prefix_pool_workspace_bytes"
                    ", so the temporary full-length KV cannot be bounded"
                )
            if attn_group_size != 1:
                raise RuntimeError(
                    "prefix-hit prefill splits micro-batches by a rank-local "
                    "budget, which a serve group of attn_tp_size>1 cannot share"
                )
            page_config = _prefix_materialization_kv_config([1])
            kv_pages = [
                temporary_kv_pages(length, page_config.page_size_tokens)
                for length in full_seq_lengths
            ]
            kv_page_cap = budget // gpu_kv_page_bytes(page_config)
        micro_batches, l2_cap = build_prefill_micro_batches(
            seq_lengths,
            token_cap,
            l2_balance=use_l2,
            single_sequence_only=single_sequence_only,
            prefix_hits=prefix_hits,
            kv_pages=kv_pages,
            kv_page_cap=kv_page_cap,
        )
        return micro_batches, l2_cap, single_sequence_only

    def _prefill_model_pass_count(
        self, ctx: PrefillModelPassCountContext, batch: List[int], *,
        _plan_prefill_micro_batches: Callable,
    ) -> int:
        """Return the number of complete model forwards local prefill will run."""
        if not batch:
            return 0
        if ctx._prefill_pool_wave is not None:
            # A pool wave runs one forward per planned chunk, not one per
            # micro-batch of whole prompts: a chunk packs pooled segments and
            # tails. The plan is identical on every rank of the serve group, so
            # the pass counts the transport padding aligns against agree.
            return len(ctx._prefill_pool_wave.plan.chunks)
        if not ctx.enable_prepack:
            micro_batch_size = (
                ctx.engine_config.Module_Batching_Config
                .MoE_prefill_micro_batch_size
            )
            return math.ceil(len(batch) / micro_batch_size)

        # The same inputs prefill_prepacked plans with: computed (suffix)
        # lengths, prompt lengths and the attached prefix of each row.
        full_seq_lengths = []
        compute_cached_tokens = []
        for local_idx in batch:
            seq = ctx.pool.get_sequence(ctx.local_to_uuid[local_idx])
            prefix_state = ctx.prefix.prefix_sequence_states.get(seq.global_idx)
            full_seq_lengths.append(seq.prompt_length)
            compute_cached_tokens.append(
                prefix_state.compute_cached_tokens
                if prefix_state is not None
                else 0
            )
        micro_batches, _, _ = _plan_prefill_micro_batches(
            [
                full - cached
                for full, cached in zip(full_seq_lengths, compute_cached_tokens)
            ],
            full_seq_lengths,
            compute_cached_tokens,
        )
        return len(micro_batches)

    def _prefill_prefix_pool_enabled(
        self, ctx: PrefillPrefixPoolEnabledContext, *, attn_group_size: int,
        _pool_prefill_group_safe: Callable[[], bool],
    ) -> bool:
        """In-wave prefix pool: prefix caching on, planner workspace set, pure DP prefill."""
        workspace = ctx.engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        if not ctx.enable_prefix_cache:
            return False
        from batchgen.prefix_reuse.config import PrefixKVGroupSemantic
        if any(
            spec.semantic is not PrefixKVGroupSemantic.FULL_KV
            for spec in ctx.prefix_runtime.group_specs
        ) and (workspace <= 0 or ctx._prefix_integrity):
            # Only the pool path serves MLA-latent prefix reuse (GLM DSA, Kimi-K3);
            # the cross-wave materialization path handles one full-K/V group.
            raise RuntimeError(
                "MLA-latent prefix reuse needs the prefill prefix pool, but this "
                "model's planner sets no pool workspace or the integrity check is on"
            )
        if workspace <= 0 or ctx._prefix_integrity:
            return False
        resident_ep_safe_fn = getattr(
            ctx.parallel_manager, "supports_resident_ep_pool_prefill", None
        )
        resident_ep_safe = (
            resident_ep_safe_fn is not None and bool(resident_ep_safe_fn())
        )
        if (
            hasattr(ctx.parallel_manager, "prefill_uses_resident_ep")
            and ctx.parallel_manager.prefill_uses_resident_ep()
            and not (resident_ep_safe and _pool_prefill_group_safe())
        ) or (
            attn_group_size != 1
            and not _pool_prefill_group_safe()
        ):
            raise RuntimeError(
                "the prefill prefix pool runs per DP rank; this model's prefill "
                "joins cross-rank collectives without declaring group-safe pool prefill"
            )
        return True

    def _pool_prefill_group_safe(self, ctx: PrefillPoolParallelContext) -> bool:
        """Whether the PSM plans ONE identical pool wave per serve group (G>1).

        At G>1 a sequence is replicated onto all G ranks of its serve group and
        every one of them prefills it, so the pool is safe only when the whole
        group runs the same chunks in the same order — the per-layer collectives
        then still pair up. The PSM declares that; the resident-EP refusal above
        stands either way, since those passes join EP-world collectives.
        """
        declares = getattr(
            ctx.parallel_manager, "supports_group_pool_prefill", None
        )
        return declares is not None and bool(declares())

    def _prefill_pool_group(
        self, ctx: PrefillPoolParallelContext, *, attn_group_size: int,
    ):
        """The process group a pool wave must be identical over; None at G==1."""
        if attn_group_size <= 1:
            return None
        group = getattr(ctx.parallel_manager, "attn_tp_group", None)
        if group is None:
            raise RuntimeError(
                "the prefill prefix pool at attn_tp_size>1 needs the attention "
                "TP process group to plan one wave per serve group"
            )
        return group

    def _prefill_pool_free_state_slots(
        self, ctx: PrefillPoolStateSlotsContext,
    ) -> int:
        """Free recurrent-state slots, or -1 when the model keeps no such state.

        A pooled segment runs as a row of its own under a pseudo sequence id, so
        it holds one slot for the whole wave on top of the wave's sequences.
        """
        manager = ctx.traj.kda_state_manager()
        if manager is None:
            return -1
        return int(manager.get_stats().num_free_state_items)

    def _next_pool_segment_sid(self, ctx: PoolSegmentSidContext) -> int:
        """Negative Host sequence ids, rank-strided so no two ranks collide."""
        return ctx.prefix.next_pool_segment_sid()

    def _prefix_rank_packing_mode(self, seqs, *, mode: str) -> bool:
        """True when this batch runs the predicted-time wave packer.

        The packer is the default assignment for a pool-served wave: it is the
        arm that gives a prefix family one group's pool and balances the groups
        by predicted prefill seconds, so leaving it off by default would make
        every ordinary wave pay for a straggler the scheduler can see coming.
        A server asks for the arrival-order assignment back with the launch
        parameter ``--prefix-rank-assignment-mode global_idx``, which is what
        the A/B arms use; it holds for every wave of the server.

        It takes NO context: the launch value its delegator resolves is all it
        reads, so there is no worker state to snapshot and an empty context
        would claim otherwise.
        """
        if mode not in ("packing_v2", "global_idx"):
            raise ValueError(
                "--prefix-rank-assignment-mode must be "
                f"'packing_v2' or 'global_idx', got {mode!r}"
            )
        return mode == "packing_v2"

    def _prefix_rank_cost_profile_disabled(self, seqs, *, value: str) -> bool:
        """The launch parameter ``--prefix-rank-cost-profile off``.

        Scoring the packer's targets by predicted seconds and balancing their
        computed tokens are the two arms of the packing comparison. The arm is
        a property of the server: every rank of every group reads the same
        launch value, so the packing stays replicated.

        It takes NO context, for the same reason as the packing-mode predicate
        above: the delegator's launch value is the whole of its input.
        """
        if value not in ("on", "off"):
            raise ValueError(
                f"--prefix-rank-cost-profile must be 'on' or 'off', got {value!r}"
            )
        return value == "off"

    def _cached_prefix_rank_cost_profile(
        self, ctx: PrefixRankCostProfileContext, disabled: bool = False, *,
        attn_group_size: int,
    ) -> Tuple[object, PrefixRankCostProfileCacheOutcome]:
        """This deployment's prefill executor cost profile, looked up once.

        Model, device properties and parallel layout are deployment constants,
        so every packer call site shares one lookup. ``None`` is a valid result:
        no profile matches, and the packer then balances computed tokens. A
        profile scores one serve group, so it is keyed by the group size too.

        Every rank must resolve the same profile, or ranks pack differently.
        Device 0 stands for the node, not this rank's own device, and
        cross-node GPU homogeneity is a deployment precondition that the launch
        identity gate verifies; no collective is run here. Each rank logs what
        it resolved, so a divergence is visible in the logs.

        The cache is keyed by ``disabled``, not a single attribute: the A/B
        switch is batch level, so one process serves both arms, and a lookup
        cached under whichever arm arrived first would pin every later batch to
        it. ``disabled`` resolves to ``None`` — the same value as "no profile
        matches", which is exactly the fallback arm the packer already has.

        The cache is the one worker container this stage writes, and the engine
        does not write it: the pre-move pair "create it when absent, then read
        it" resolves here as a LOCAL copy seeded from the context (``None`` is
        that ``hasattr`` miss), so the key test and the tail lookup below are
        the pre-move ones, and the single entry a miss adds travels back in
        :class:`PrefixRankCostProfileCacheOutcome`. The delegator performs the
        create and the add, in that original order.
        """
        _prefix_rank_cost_profiles = dict(ctx._prefix_rank_cost_profiles or {})
        cache_entry = PREFILL_UNCHANGED
        key = bool(disabled)
        if key not in _prefix_rank_cost_profiles:
            from batchgen.prefix_reuse.executor_cost import find_executor_cost_profile

            G = attn_group_size
            group_size = G if G > 1 else 1
            if key:
                profile = None
            else:
                props = torch.cuda.get_device_properties(0)
                profile = find_executor_cost_profile(
                    ctx.model_name or "",
                    (props.major, props.minor),
                    props.total_memory,
                    ctx.world_size,
                    group_size,
                )
            _prefix_rank_cost_profiles[key] = profile
            cache_entry = (key, profile)
            logging.info(
                "[PREFIX_PACK] rank %d executor cost profile: model=%s "
                "group_size=%d disabled=%d -> %s",
                ctx.rank,
                (ctx.model_name or "").lower().rsplit("/", 1)[-1],
                group_size,
                int(key),
                "none" if profile is None
                else f"{profile.model}/{profile.machine}/g{profile.group_size}",
            )
        return (
            _prefix_rank_cost_profiles[key],
            PrefixRankCostProfileCacheOutcome(cache_entry),
        )

    def _materialized_prefix_hits(
        self, ctx: MaterializedPrefixHitsContext, seqs, *, page_tokens: int,
        group,
        _trajectory_commit_requested: Callable,
        _trajectory_tokens: Callable,
        _unmaterializable_frontier: Callable,
        _owns_host_kv: Callable,
    ):
        """``(hits, confirmed, pages, drops)`` for this wave's trajectory re-entries.

        M3 Slice 3, the plan input. EVERY rank of a serve group must derive
        the SAME hit set BEFORE planning, or two ranks pack different chunks
        of the per-layer collectives that pair them up. So the set is read
        from the MIRRORED session index -- replicated read-only data every
        rank folded from the same gather -- and never from the frontier
        registry, which only the group's host-KV leader holds. At G==1 a rank
        is its own group, and its own live attachments are that same data.

        ``confirmed`` is this rank's vote on whether the mirrored set is still
        true. The index distributes on the prefill-config mirror, so it lags a
        commit by one flag-on pass (Slice 3a addendum): a session that has
        advanced or been evicted since would otherwise be materialized from
        pages nobody holds any more. The leader compares the mirrored boundary
        against the record it is holding a reference on; a rank with no
        opinion votes yes and the group reduces with MIN, so one leader's
        "no" takes the whole group back to recomputing.

        ``pages`` maps a hit's wave index to the frontier's resident Host
        pages per KV group -- known only to the leader, which mirrors them to
        the group inside this same pass.

        ``drops`` maps the wave index of every row this pass found a reason
        NOT to plan to that reason, so the plan can decline the row's restore
        by name. Only a rank holding the row's live attachment acts on it.

        The ``attached_tokens < boundary`` veto stays: the frontier record's
        reference pins only its snapshot and registry entry, while the MLA
        pages ``[0, boundary)`` the load reads are kept resident by the row's
        own prefix-cache attachment alone (an eviction under a referenced
        record releases the pages first and only then refuses the record).

        Both owned stores are READ-ONLY here, through the context: the session
        index and the live attachments are the trajectory store's, the prefix
        states are the prefix-reuse owner's, and this body changes neither.
        The four collaborators arrive as keyword-only callables -- the worker's
        own methods of those names, which is what the pre-move body called;
        each has a different read set from this one, the frontier predicate
        included (it reads no worker state at all).
        """
        from batchgen.prefix_reuse.wave_plan import MaterializedPrefix

        if not _trajectory_commit_requested(seqs):
            return [], True, {}, {}
        digest = ctx.prefix_runtime.namespace_digest
        index = ctx.traj.trajectory_session_groups
        hits: List[MaterializedPrefix] = []
        pages: Dict[int, Dict[int, List[int]]] = {}
        drops: Dict[int, str] = {}
        confirmed = True
        unknown = 0
        for position, seq in enumerate(seqs):
            if seq is None:
                continue
            attachment = ctx.traj.trajectory_attachments.get(int(seq.global_idx))
            if group is None:
                # Own group: no peer to agree with, so the live record is the
                # only truth there is.
                if attachment is None:
                    unknown += 1
                    continue
                boundary = int(attachment.boundary_tokens)
                entry_group = int(attachment.owning_group_id)
            else:
                entry = None if index is None else index.resolve(
                    namespace_digest=digest,
                    prompt_token_ids=_trajectory_tokens(
                        seq, length=seq.prompt_length
                    ).tolist(),
                )
                if entry is None:
                    unknown += 1
                    drops[position] = (
                        "the mirrored session index does not place this session"
                    )
                    continue
                boundary = int(entry.boundary_tokens)
                entry_group = int(entry.owning_group_id)
            reason = _unmaterializable_frontier(
                seq, boundary=boundary, owning_group_id=entry_group,
                page_tokens=page_tokens,
            )
            if reason is not None:
                logging.info(
                    "[PREFIX_POOL] Rank %s sequence %s continues a frontier at "
                    "%s token(s) the pool cannot materialize (%s); it is "
                    "prefilled in full",
                    ctx.rank, int(seq.global_idx), boundary, reason,
                )
                drops[position] = f"the pool cannot materialize it ({reason})"
                continue
            hits.append(MaterializedPrefix(index=position, tokens=boundary))
            if attachment is None:
                if _owns_host_kv(seq):
                    # This rank holds the registry the index came from and has
                    # no live record for it: the mirror is stale.
                    logging.warning(
                        "[PREFIX_POOL] Rank %s holds no live frontier for "
                        "sequence %s, which the mirrored session index places "
                        "at boundary %s; the group recomputes this wave",
                        ctx.rank, int(seq.global_idx), boundary,
                    )
                    confirmed = False
                continue
            if int(attachment.boundary_tokens) != boundary:
                logging.warning(
                    "[PREFIX_POOL] Rank %s holds sequence %s's frontier at "
                    "boundary %s but the mirrored index says %s; the group "
                    "recomputes this wave",
                    ctx.rank, int(seq.global_idx),
                    int(attachment.boundary_tokens), boundary,
                )
                drops[position] = (
                    f"the live frontier is at boundary "
                    f"{int(attachment.boundary_tokens)} but the mirrored index "
                    f"says {boundary}"
                )
                confirmed = False
                continue
            state = ctx.prefix.prefix_sequence_states.get(int(seq.global_idx))
            attached = 0 if state is None else int(state.attached_tokens)
            if attached < boundary:
                # The resident pages the load reads are kept resident by this
                # sequence's own prefix-cache attachment, so that attachment
                # must already cover the frontier. It normally covers more (the
                # lookup attaches the longest resident prefix); less means the
                # cache does not in fact hold what the index advertised.
                logging.warning(
                    "[PREFIX_POOL] Rank %s: sequence %s holds %s attached "
                    "prefix token(s), fewer than the %s-token frontier the "
                    "index advertised; the group recomputes",
                    ctx.rank, int(seq.global_idx), attached, boundary,
                )
                drops[position] = (
                    f"its prefix-cache attachment covers {attached} token(s), "
                    f"short of the {boundary}-token frontier it must keep "
                    "resident"
                )
                confirmed = False
                continue
            record_pages = {
                int(group_id): [int(page) for page in page_ids]
                for group_id, page_ids in
                attachment.record.page_ids_by_group.items()
            }
            if not record_pages:
                logging.warning(
                    "[PREFIX_POOL] Rank %s: sequence %s's frontier record "
                    "names no resident Host page; the group recomputes",
                    ctx.rank, int(seq.global_idx),
                )
                drops[position] = "its frontier record names no resident Host page"
                confirmed = False
                continue
            pages[position] = record_pages
        if unknown:
            # A fresh (turn-1) prompt legitimately continues nothing, so this
            # is one aggregate line, not a per-sequence warning. It exists so
            # a wave whose EVERY continuation misses -- the mirrored index
            # lagging its leader's registry -- is visible in the log instead
            # of silently planning an unpooled wave.
            logging.info(
                "[PREFIX_POOL] Rank %s: %s of %s flag-on sequence(s) continue "
                "no session known to %s; they are prefilled in full",
                ctx.rank, unknown, len(seqs),
                "this rank's live attachments" if group is None
                else "the mirrored session index",
            )
        return hits, confirmed, pages, drops

    def _unmaterializable_frontier(
        self, seq, *, boundary: int, owning_group_id: int, page_tokens: int
    ) -> Optional[str]:
        """Why this frontier cannot become a pool segment, or None.

        Each reason is a property of the wave, identical on every rank that
        derived the same hit, so skipping on it keeps the plans identical.

        It takes NO context: every reason is read off the sequence and the
        wave's own numbers, so there is no worker state to snapshot and an
        empty context would claim otherwise.
        """

        if boundary <= 0 or boundary % int(page_tokens):
            return "boundary_off_the_page_grid"
        if boundary > int(seq.prompt_length) - 1:
            # The last prompt token must stay private: it produces the logit.
            return "no_private_token_left"
        if int(seq.decode_dp_group or 0) != int(owning_group_id):
            # The snapshot is head-sharded for the owning group, so a
            # sequence serving elsewhere could not restore its state.
            return "serving_group_is_not_the_owning_group"
        return None

    def _plan_prefill_pool_wave(
        self, ctx: PrefillPoolWavePlanContext, uuids, prefix_states, *,
        token_cap,
        _trajectory_tokens: Callable,
        _prefill_pool_group: Callable,
        _prefill_pool_layout: Callable,
        _prefill_pool_free_state_slots: Callable[[], int],
        _prefill_pool_psm_layout: Callable,
        _materialized_prefix_hits: Callable,
        _check_pool_plan_identical: Callable,
        _replace_prefix_lookup_hits: Callable,
        _settle_trajectory_restore_plan: Callable,
    ):
        """Plan this rank's in-wave sharing. CPU-side: the GPU pool is built in
        the prefill phase (`_construct_prefill_pool`), after configure_prefill
        settles the device layout.

        A prompt re-entering after eviction is planned like any other: its
        reconstructed tokens are its prompt. A pooled member's cross-wave
        lookup hit is released and its chain recomputed in-wave; when this
        returns None the wave keeps its lookup hits (the caller releases them
        for a model whose reuse only the pool can serve).

        The page budget is the prefill-phase free memory measured after the
        previous configure_prefill — a deployment constant, so the first wave
        after startup runs unpooled and seeds the measurement.

        At G>1 every rank of the serve group runs this over the same sequences
        and must come out with the same plan: the page and state-slot budgets
        are reduced to the group MIN and the plan digest is compared inside the
        group, so every early return and every chunk is group-identical.

        The plan is also the trajectory RESTORE decision: a row whose frontier
        it materializes carries ``trajectory_restore_boundary`` and starts its
        compute exactly there; every other live trajectory attachment of the
        wave is declined here, at plan time, with the reason it was dropped
        (``_settle_trajectory_restore_plan``) -- on every return path.

        The group reduction is this stage's ONE collective and it does not
        move: ``dist.all_reduce`` keeps its single enclosing condition
        (``group is not None``, i.e. G>1), it stays between the tensor that
        carries this rank's three budgets and the first read of the reduced
        ones, and it still runs BEFORE the plan-digest ``dist.all_gather``
        that ``_check_pool_plan_identical`` issues one level down, so every
        rank of a serve group issues the same two collectives in the same
        order.

        The budget arithmetic is design clause C7 and is untouched: the pool
        chunk cap is still ``max(0, (total_pages - len(prompts)) // 2) *
        page_tokens``, the planner still gets ``pool_pages=total_pages -
        scratch``, the segment allowance is still ``max(0, state_slots -
        len(prompts))``, and both refusals keep their comparison operand order
        (``total_pages <= scratch``, ``0 <= state_slots <
        state_slots_needed``). Not one computed quantity became a passed-in
        one.

        Nothing is written through the seam: the planned wave is this body's
        RETURN value and the worker's caller binds the attribute from it, so
        this operation declares no outcome. Each of the nine collaborators has
        its own read set -- the pool group and the PSM layout read the PSM
        handle, the row layout its model-and-cache pair, the free slots the
        trajectory store, the hits and the two settlements the owned stores,
        the plan identity the rank and the device, the prompt reader the
        trajectory book -- so each arrives as the worker delegator the
        pre-move body called.
        """
        from batchgen.kv_cache.host_kv_mananger_config import build_gpu_kv_config
        from batchgen.prefix_reuse.levels import order_chunk_items_by_level
        from batchgen.prefix_reuse.pool import scratch_pages_bound
        from batchgen.prefix_reuse.wave_plan import (
            plan_wave_prefix_sharing,
            validate_wave_prefix_plan,
        )
        from batchgen.prefix_reuse.wave_runtime import PoolWave

        seqs = [ctx.pool.get_sequence(uuid) for uuid in uuids]
        total_pages = ctx._prefill_pool_page_budget
        if total_pages is None:
            # Budget seeding is part of configure_prefill, which every rank of
            # a wave runs in the same step, so an unmeasured budget is
            # group-uniform. Declining before the group lookup also keeps the
            # first wave off attn_tp_group, which the PSM publishes only once
            # prefill has configured.
            logging.info(
                "[PREFIX_POOL] Rank %s first wave keeps the existing path: "
                "prefill-phase pool budget not yet measured",
                ctx.rank,
            )
            _settle_trajectory_restore_plan(
                seqs, {}, "the prefill-phase pool budget is not yet measured"
            )
            return None
        group = _prefill_pool_group()
        prompts = [
            _trajectory_tokens(seq, length=seq.prompt_length).tolist()
            for seq in seqs
        ]
        page_tokens = int(ctx.prefix_runtime.group_specs[0].raw_page_tokens)
        geometry = build_gpu_kv_config(ctx.huggingface_ckpt_name, [page_tokens])
        with_v, indexer_layers, indexer_dim = _prefill_pool_layout(geometry)
        # Planned before this wave's phase transition (the live phase may still
        # be decode) and on this group's subset of the wave: the cap is the
        # server's, the one every wave and every group runs under, resolved by
        # the worker's delegator and handed over explicitly.
        chunk_tokens = token_cap
        state_slots = _prefill_pool_free_state_slots()
        # M3 Slice 3: the wave's trajectory re-entry hits, derived from
        # replicated data so every rank of the group has the same set, plus
        # this rank's vote on whether that set is still live.
        hits, hits_confirmed, hit_pages, drops = _materialized_prefix_hits(
            seqs, page_tokens=page_tokens, group=group
        )
        if group is not None:
            # Reached by every rank of the group (uuids is the group's sequence
            # set): the tightest rank's budget is the group's, so the identical
            # prompts then give every rank the identical plan. The
            # materialization vote rides the SAME reduce -- it decides the
            # plan, so it has to be settled before the plan is built, and a
            # second collective here would be a second place to diverge.
            budget = torch.tensor(
                [total_pages, state_slots, 1 if hits_confirmed else 0],
                dtype=torch.int64,
                device=ctx.torch_device,
            )
            dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=group)
            total_pages = int(budget[0].item())
            state_slots = int(budget[1].item())
            hits_confirmed = bool(int(budget[2].item()))
        if hits and not hits_confirmed:
            logging.warning(
                "[PREFIX_POOL] Rank %s drops %d materialized prefix(es): the "
                "serve group could not confirm the mirrored frontier set; the "
                "wave recomputes them",
                ctx.rank, len(hits),
            )
            for hit in hits:
                drops.setdefault(
                    int(hit.index),
                    "the serve group could not confirm the mirrored frontier set",
                )
            hits = []
        # The pool holds EVERY token of a chunk, tails as well as segments,
        # so a chunk wider than the pool can never be planned; leave half the
        # pages for the pooled segments those tails read. This invariant holds
        # for every pool model (with or without a custom PSM pool layout): an
        # uncapped token_cap (e.g. 131K tokens = 2,048 scratch pages) can
        # otherwise leave fewer segment pages than a single 64K shared prefix.
        pool_chunk_tokens = (
            max(0, (total_pages - len(prompts)) // 2) * page_tokens
        )
        if pool_chunk_tokens < chunk_tokens:
            logging.info(
                "[PREFIX_POOL] Rank %s caps the pool chunk at %d tokens "
                "(cap %d): %d pool pages hold every chunk token",
                ctx.rank, pool_chunk_tokens, chunk_tokens, total_pages,
            )
            chunk_tokens = pool_chunk_tokens
        scratch = scratch_pages_bound(
            chunk_tokens, max(len(prompt) for prompt in prompts), len(prompts), page_tokens
        )
        if total_pages <= scratch:
            logging.info(
                "[PREFIX_POOL] Rank %s wave keeps the existing path: pool %d pages <= scratch %d",
                ctx.rank, total_pages, scratch,
            )
            _settle_trajectory_restore_plan(
                seqs, drops,
                f"the wave is not pooled: pool {total_pages} pages <= scratch "
                f"{scratch}",
            )
            return None
        # A model that declares group-safe pool prefill (K3) writes a chunk's KV
        # before attending over it AND runs its recurrent layers level by level,
        # so a whole prefix tree finishes in one forward. Read from the PSM like
        # the pool layout above; GPT-OSS and GLM declare neither.
        declares = getattr(ctx.parallel_manager, "supports_group_pool_prefill", None)
        level_wise = declares is not None and bool(declares())
        plan_kwargs = dict(
            block_tokens=page_tokens,
            pool_pages=total_pages - scratch,
            chunk_tokens=chunk_tokens,
            # Every GLM prefill forward streams all experts, so a chunk is
            # expensive; its attention writes the chunk's KV before reading it.
            same_chunk_ancestors=level_wise or not with_v,
            # DSA pool attention gathers every row's prefix indexer keys (bf16
            # plus an FP8 copy, ~384 B each); keep that inside the workspace.
            chunk_keys=None if with_v else 8 * 1024 * 1024,
        )
        if hits and not plan_kwargs["same_chunk_ancestors"]:
            # A model whose rows cannot read a segment resident in their own
            # chunk cannot run a load either; named here rather than refused
            # inside the planner on every wave.
            logging.info(
                "[PREFIX_POOL] Rank %s drops %d materialized prefix(es): this "
                "model's pool does not read a segment resident in its own "
                "chunk",
                ctx.rank, len(hits),
            )
            for hit in hits:
                drops.setdefault(
                    int(hit.index),
                    "this model's pool does not read a segment resident in its "
                    "own chunk",
                )
            hits = []
        # Every computed segment holds a recurrent-state slot for the wave on
        # top of the wave's own sequences, so the planner pools only as many
        # (the highest-saving ones) as the group-MIN slot budget leaves spare,
        # instead of declining the whole wave when the full tree does not fit.
        if state_slots >= 0:
            plan_kwargs["max_computed_segments"] = max(0, state_slots - len(prompts))
        # The planner decides per row which hits it materializes (arbitration
        # against the in-wave pool, then partial fit) and names every one it
        # declines. Deterministic in the group's own inputs (the same prompts,
        # the same hit set, the same group-MIN budget), so every rank of the
        # group keeps and declines the same rows.
        plan = plan_wave_prefix_sharing(prompts, materialized=hits, **plan_kwargs)
        if plan.declined_materialized:
            logging.warning(
                "[PREFIX_POOL] Rank %s plans %d of %d materialized prefix(es); "
                "declined by the planner: %s",
                ctx.rank, len(hits) - len(plan.declined_materialized),
                len(hits),
                ", ".join(
                    f"sequence {int(seqs[index].global_idx)} ({reason})"
                    for index, reason in plan.declined_materialized
                ),
            )
            for index, reason in plan.declined_materialized:
                drops.setdefault(int(index), f"the wave planner declined it ({reason})")
        if level_wise:
            # Rows grouped by level, so a recurrent layer runs one packed call
            # per level, each after the level that left its parents' state.
            plan = order_chunk_items_by_level(plan)
        validate_wave_prefix_plan(plan, prompts)
        _check_pool_plan_identical(plan, group)
        # Nothing shared, or no room for the state: a pooled segment is a prefill
        # row of its own, so on a model with per-sequence recurrent state it
        # holds a slot of its own until the wave ends. The slot budget is the
        # group MIN, so this decline is group-uniform like every other.
        # A materialized segment is no row, so it holds no recurrent state
        # slot; only the segments a row computes do.
        state_slots_needed = (
            len(plan.segments) - len(plan.materialized_segments) + len(prompts)
        )
        if not plan.segments or 0 <= state_slots < state_slots_needed:
            logging.info(
                "[PREFIX_POOL] Rank %s wave keeps the existing path: %d segments "
                "shared, %d state slots needed, %d free",
                ctx.rank, len(plan.segments), state_slots_needed, state_slots,
            )
            _settle_trajectory_restore_plan(
                seqs, drops,
                f"the wave is not pooled: {len(plan.segments)} segment(s), "
                f"{state_slots_needed} state slot(s) needed, {state_slots} free",
            )
            return None
        wave = PoolWave(
            plan=plan,
            prompts=prompts,
            uuids=list(uuids),
            global_ids=[seq.global_idx for seq in seqs],
            page_tokens=page_tokens,
            total_pages=total_pages,
            scratch_pages=scratch,
        )
        for segment_id in sorted(wave.materialized):
            members = plan.segments[segment_id].members
            source = next(
                (hit_pages[index] for index in members if index in hit_pages),
                None,
            )
            if source is None:
                # A follower holds no record: the leader mirrors these pages
                # inside this same pass, before the forward reads them.
                continue
            wave.bind_materialized_host_pages(segment_id, source)
        # A materialized member's chain IS its frontier, so its compute start
        # is the snapshot boundary: that row, and only that row, restores.
        restore_boundaries = {
            index: wave.chain_tokens(index)
            for segment_id in wave.materialized
            for index in plan.segments[segment_id].members
        }
        _replace_prefix_lookup_hits(
            seqs, prefix_states,
            [wave.chain_tokens(index) for index in range(len(seqs))],
            retain=frozenset(restore_boundaries),
            restore_boundaries=restore_boundaries,
        )
        _settle_trajectory_restore_plan(
            seqs, drops, "the wave plan does not materialize its frontier"
        )
        logging.info(
            "[PREFIX_POOL] Rank %s wave plan: %d prompts, %d segments, %d chunks, "
            "threshold %s, compute %d of %d prompt tokens, %d pool pages "
            "(%d for segments, %d scratch)",
            ctx.rank, len(prompts), len(plan.segments), len(plan.chunks), plan.threshold,
            plan.computed_tokens, plan.prompt_tokens, total_pages,
            total_pages - scratch, scratch,
        )
        return wave

    def _prefill_pool_psm_layout(self, ctx: PrefillPoolParallelContext):
        """The PSM's pool-geometry override, or None to use the Host geometry.

        A model whose pool holds the EXPANDED heads (K3: 192-wide K and
        128-wide V per LOCAL head against one 576-wide latent) takes its pool
        geometry from the PSM; the Host geometry is the pool's only while
        prefill attention reads exactly what the Host stores.
        """
        layout = getattr(ctx.parallel_manager, "prefill_pool_layout", None)
        return layout() if layout is not None else None

    def _prefill_pool_page_dims(
        self, ctx: PrefillPoolParallelContext, geometry,
    ) -> tuple:
        """(layers, heads, k_head_dim, v_head_dim) of one pool page row.

        The PSM override is a sibling with the SAME context, so it is called
        with this one rather than through the worker delegator, which added
        nothing but the engine lookup.
        """
        layout = self._prefill_pool_psm_layout(ctx)
        if layout:
            return (
                int(layout["num_layers"]),
                int(layout["num_kv_heads"]),
                int(layout["k_head_dim"]),
                int(layout["v_head_dim"]),
            )
        return (
            geometry.num_layers,
            geometry.num_k_heads,
            geometry.k_head_dim,
            geometry.k_head_dim,
        )

    def _prefill_pool_page_bytes(
        self, ctx: PrefillPoolPageBytesContext, *,
        _prefill_pool_layout: Callable,
        _prefill_pool_page_dims: Callable,
    ) -> int:
        from batchgen.kv_cache.host_kv_mananger_config import build_gpu_kv_config

        page_tokens = int(ctx.prefix_runtime.group_specs[0].raw_page_tokens)
        geometry = build_gpu_kv_config(ctx.huggingface_ckpt_name, [page_tokens])
        element = torch.empty((), dtype=geometry.kv_dtype).element_size()
        with_v, indexer_layers, indexer_dim = _prefill_pool_layout(geometry)
        layers, heads, k_head_dim, v_head_dim = _prefill_pool_page_dims(geometry)
        return (
            layers * page_tokens * heads
            * (k_head_dim + (v_head_dim if with_v else 0))
            + len(indexer_layers) * page_tokens * indexer_dim
        ) * element

    def _measure_prefill_prefix_kv_budget(
        self, ctx: PrefillPrefixKVBudgetContext, *,
        _prefill_prefix_pool_enabled: Callable[[], bool],
        _prefill_pool_page_bytes: Callable[[], int],
    ) -> PrefillPrefixKVBudgetOutcome:
        """Measure the prefill-phase prefix KV budget. Runs after every
        configure_prefill while prefix caching is on; the device layout at
        that point is a deployment constant, so the measurement is stable.

        The planner's ``prefill_prefix_pool_workspace_bytes`` is the forward
        workspace of one prefill micro-batch; the free memory beside it is the
        prefix KV a prefill forward may hold, either the in-wave pool's pages
        or the temporary full-length KV of a cross-wave prefix hit. A model
        whose planner sets no workspace has no such budget (None).

        The device synchronize stays exactly where it was, between the pool
        predicate and the cache release: the free-memory read that follows is
        only true once every queued kernel has retired, and nothing may be
        inserted on either side of it.

        Both budgets are worker attributes, so they travel back in
        :class:`PrefillPrefixKVBudgetOutcome` for the delegator to apply in
        the pre-move order. The two collaborators have their own read sets and
        arrive as the worker delegators the pre-move body called; the
        page-byte one must stay a delegator, because it is what applies the
        layout cache the DSA layout walk fills in.
        """
        from batchgen.prefix_reuse.pool import pool_pages_from_budget

        # Rebound only past the pool gate below, so this field stays at the
        # sentinel on the early exit; ``None`` could not stand for that,
        # because it is the KV budget's own "no workspace" value.
        _prefill_pool_page_budget = PREFILL_UNCHANGED
        pool_enabled = _prefill_prefix_pool_enabled()
        torch.cuda.synchronize(ctx.torch_device)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(ctx.local_rank)
        batching = ctx.engine_config.Module_Batching_Config
        workspace = int(batching.prefill_prefix_pool_workspace_bytes)
        kv_budget = max(0, free_bytes - workspace) if workspace > 0 else None
        if kv_budget != ctx._prefill_prefix_kv_budget_bytes:
            logging.info(
                "[PREFIX_KV] Rank %s prefill-phase prefix KV budget: %s B "
                "(%d B free, %d B workspace, was %s)",
                ctx.rank, kv_budget, free_bytes, workspace,
                ctx._prefill_prefix_kv_budget_bytes,
            )
        _prefill_prefix_kv_budget_bytes = kv_budget
        if not pool_enabled:
            return PrefillPrefixKVBudgetOutcome(
                _prefill_prefix_kv_budget_bytes, _prefill_pool_page_budget,
            )
        budget = pool_pages_from_budget(
            free_bytes, workspace, _prefill_pool_page_bytes(),
        )
        previous = ctx._prefill_pool_page_budget
        _prefill_pool_page_budget = budget
        if previous is None or previous != budget:
            logging.info(
                "[PREFIX_POOL] Rank %s prefill-phase pool budget: %d pages "
                "(%d B free, %d B workspace, was %s)",
                ctx.rank, budget, free_bytes,
                int(batching.prefill_prefix_pool_workspace_bytes), previous,
            )
        return PrefillPrefixKVBudgetOutcome(
            _prefill_prefix_kv_budget_bytes, _prefill_pool_page_budget,
        )

    def _construct_prefill_pool(
        self, ctx: PrefillPoolConstructionContext, wave, *,
        _prefill_pool_group: Callable,
        _prefill_pool_page_bytes: Callable[[], int],
        _prefill_pool_layout: Callable,
        _prefill_pool_page_dims: Callable,
        _new_pool_kernel_dump_recorder: Callable,
        _pool_pad_poison_enabled: Callable,
    ) -> PrefillPoolBaseOutcome:
        """Build the planned wave's GPU pool and executor in the prefill phase.

        The budget reduction is a group collective and it does not move:
        ``dist.all_reduce`` sits under the one condition the pre-move body
        gave it (``group is not None``, i.e. G>1), between the tensor that
        carries this rank's budget and the first read of the reduced value.
        The group handle is the only thing it is conditional on, so every rank
        of a serve group issues it, in this position, exactly once.

        The wave's own fields (``pool``, ``executor``) and the pool's dump
        recorder are set on objects the caller owns, in place. The one worker
        attribute, the device-memory baseline, travels back in
        :class:`PrefillPoolBaseOutcome`. All six collaborators are the worker
        delegators the pre-move body called, and not one of them shares this
        read set: the page dims and the pool group take the PSM context, the
        row layout its own model-and-cache context, the page bytes the
        deployment pair, the pad-poison predicate the probe context, and the
        kernel-dump recorder is still worker-shaped until D7.4.
        """
        from batchgen.prefix_reuse.executor import PoolChunkExecutor
        from batchgen.prefix_reuse.pool import PrefillPrefixPool

        num_pages = wave.total_pages
        budget = ctx._prefill_pool_page_budget
        group = _prefill_pool_group()
        if group is not None:
            # One pool size per serve group: a rank-local jitter shrink (or a
            # rank-local failure) would leave the group's ranks in different
            # chunk shapes mid-collective. The tightest rank decides.
            reduced = torch.tensor(
                [-1 if budget is None else int(budget)],
                dtype=torch.int64,
                device=ctx.torch_device,
            )
            dist.all_reduce(reduced, op=dist.ReduceOp.MIN, group=group)
            budget = None if int(reduced.item()) < 0 else int(reduced.item())
        if budget is not None and budget < num_pages:
            # Free-memory jitter of a few pages between measurements is not
            # layout drift. The pool only ever needs the planned segment peak
            # plus the executor's exact transient bound; shrink to the fresh
            # budget when that still fits, fail loud when it cannot.
            required = wave.plan.peak_pool_pages + wave.scratch_pages
            if budget < required:
                raise RuntimeError(
                    f"Rank {ctx.rank}: prefill pool budget shrank to {budget} "
                    f"pages below the required {required} (peak "
                    f"{wave.plan.peak_pool_pages} + scratch {wave.scratch_pages})"
                )
            logging.info(
                "[PREFIX_POOL] Rank %s pool shrinks to the fresh budget: "
                "%d pages (planned %d, required %d)",
                ctx.rank, budget, num_pages, required,
            )
            num_pages = budget
        from batchgen.kv_cache.host_kv_mananger_config import build_gpu_kv_config

        geometry_page_bytes = _prefill_pool_page_bytes()
        geometry = build_gpu_kv_config(ctx.huggingface_ckpt_name, [wave.page_tokens])
        with_v, indexer_layers, indexer_dim = _prefill_pool_layout(geometry)
        pool_layers, pool_heads, k_head_dim, v_head_dim = (
            _prefill_pool_page_dims(geometry)
        )
        pool = PrefillPrefixPool(
            num_layers=pool_layers,
            num_pages=num_pages,
            page_tokens=wave.page_tokens,
            num_kv_heads=pool_heads,
            head_dim=k_head_dim,
            dtype=geometry.kv_dtype,
            device=ctx.torch_device,
            with_v=with_v,
            v_head_dim=v_head_dim,
            indexer_layers=indexer_layers,
            indexer_dim=indexer_dim,
        )
        if pool.page_bytes != geometry_page_bytes:
            raise RuntimeError(
                f"prefix pool page is {pool.page_bytes} B, budget assumed "
                f"{geometry_page_bytes} B"
            )
        wave.pool = pool
        pool.kernel_dump = _new_pool_kernel_dump_recorder(wave)
        wave.executor = PoolChunkExecutor(
            wave.plan, wave.prompts, pool,
            pad_poison=_pool_pad_poison_enabled(wave),
        )
        free_after, device_total = torch.cuda.mem_get_info(ctx.local_rank)
        reserved = torch.cuda.memory_reserved(ctx.local_rank)
        _prefill_pool_base = (
            torch.cuda.memory_allocated(ctx.local_rank),
            reserved,
            device_total - free_after - reserved,
        )
        torch.cuda.reset_peak_memory_stats(ctx.local_rank)
        logging.info(
            "[PREFIX_POOL] Rank %s pool up: %d pages (%d B each, %d segments)",
            ctx.rank, pool.num_pages, pool.page_bytes, len(wave.plan.segments),
        )
        return PrefillPoolBaseOutcome(_prefill_pool_base)

    def _check_pool_plan_identical(
        self, ctx: PoolPlanIdentityContext, plan, group, *,
        attn_group_size: int,
    ) -> None:
        """Raise unless every rank of the serve group planned the same wave.

        Deterministic planning over replicated prompts and a group-MIN budget
        gives one plan per group. A divergence would send two ranks through
        different chunks of the per-layer collectives that pair them up, so it
        is named here instead of deadlocking or corrupting a row later. No-op at
        G==1, where the rank's plan is its own.

        The ``dist.all_gather`` does not move: it stays under the one exit the
        pre-move body had above it (``group is None``, i.e. G==1), after the
        whole digest has been hashed and before the digests are compared.
        Nothing is written here, so this operation declares no outcome.
        """
        if group is None:
            return
        hasher = hashlib.blake2b(digest_size=7)
        for chunk in plan.chunks:
            for item in chunk.items:
                hasher.update(
                    f"{item.kind}:{item.ref}:{item.token_start}:"
                    f"{item.token_end}:{item.prefix_segments};".encode()
                )
            hasher.update(f"|{chunk.release_after}|".encode())
        digest = torch.tensor(
            [int.from_bytes(hasher.digest(), "little")],
            dtype=torch.int64,
            device=ctx.torch_device,
        )
        gathered = [
            torch.zeros_like(digest) for _ in range(attn_group_size)
        ]
        dist.all_gather(gathered, digest, group=group)
        if len({int(item.item()) for item in gathered}) != 1:
            raise RuntimeError(
                f"Rank {ctx.rank}: the prefill prefix pool plan diverged inside "
                f"the serve group ({len(plan.chunks)} chunks, "
                f"{len(plan.segments)} segments, digest {int(digest.item())})"
            )

    def _prefill_pool_layout(
        self, ctx: PrefillPoolLayoutContext, geometry, *,
        _prefill_host_view_is_dual: Callable[[], bool],
        _prefill_pool_psm_layout: Callable,
    ) -> Tuple[tuple, PrefillPoolLayoutOutcome]:
        """(with_v, indexer_layers, indexer_dim) of this model's prefill pool.

        A DSA model (dual Host KV) pools the indexer keys of its full (top-k
        computing) layers next to its attention rows; a non-DSA model pools
        K/V and no index keys.

        Whether the pool carries V is a property of the POOL ROW, not of DSA:
        the row's owner is the PSM's ``prefill_pool_layout`` when it declares
        one (a model whose pool holds the expanded per-head K AND V, as
        ``_prefill_pool_page_dims`` already reads for the widths), otherwise
        the Host geometry, whose DSA form is a single latent with no V side.
        Deciding it from "is the coordinator dual" instead would drop the V
        rows of any DSA model that pools expanded heads while
        ``_prefill_pool_page_dims`` kept declaring ``v_head_dim``, and the
        two would disagree silently -- ``PrefillPrefixPool`` simply leaves
        ``self.v`` as None.

        The cache is the one worker attribute here and it travels back in
        :class:`PrefillPoolLayoutOutcome`: the two early exits write nothing
        and leave the field at the sentinel, and the DSA walk's single write
        is the statement before its return, so the delegator applies it in the
        pre-move order with nothing in between. The dual-host predicate and
        the PSM override are collaborators rather than siblings taking this
        context: the first is the worker's isinstance carve-out and the second
        reads the PSM handle, which this context does not carry.
        """
        _prefill_pool_layout_cache = PREFILL_UNCHANGED
        if not _prefill_host_view_is_dual():
            return (True, (), 0), PrefillPoolLayoutOutcome(
                _prefill_pool_layout_cache
            )
        psm_layout = _prefill_pool_psm_layout()
        with_v = bool(psm_layout and int(psm_layout["v_head_dim"]) > 0)
        if ctx.model is None:
            # Wave planning runs at reservation time (decode phase), where the
            # model object is not resident. The layout is a model constant and
            # the budget gate guarantees a prefill measured it before any wave
            # plans, so the cached copy is always available here.
            cached = ctx._prefill_pool_layout_cache
            if cached is None:
                raise RuntimeError(
                    "DSA prefill pool: layout requested before the first "
                    "prefill measured it"
                )
            return cached, PrefillPoolLayoutOutcome(_prefill_pool_layout_cache)
        # The layers' own indexers decide what prefill scores and offloads: a
        # shared layer has none and reuses the previous full layer's top-k.
        indexers = {}
        for layer_idx, layer in enumerate(ctx.model.model.layers):
            attn = getattr(layer.self_attn, "module", layer.self_attn)
            if getattr(attn, "indexer", None) is not None:
                indexers[layer_idx] = attn.indexer
        # Compare against the primary cache's LOGICAL depth, not its row count:
        # a profile that stores its attention layers densely carries a
        # logical->physical map (Kimi-K3's 93 engine layers -> 24 MLA rows), and
        # `num_layers` is then the physical row count, which no model's layer
        # stack is ever equal to. The check is "does this cache describe this
        # model's depth", so it must read whichever of the two the profile
        # declares -- a table lookup, not a per-model branch.
        logical_map = getattr(geometry, "logical_to_physical_layer", None)
        kv_depth = len(logical_map) if logical_map else geometry.num_layers
        if not indexers or len(ctx.model.model.layers) != kv_depth:
            raise RuntimeError(
                "DSA prefill pool: indexer layers do not match the KV geometry "
                f"({len(indexers)} indexer layers, {len(ctx.model.model.layers)} "
                f"engine layers, KV logical depth {kv_depth})"
            )
        dims = {int(indexer.index_head_dim) for indexer in indexers.values()}
        if len(dims) != 1:
            raise RuntimeError(f"DSA prefill pool: mixed indexer head dims {sorted(dims)}")
        layout = (with_v, tuple(indexers), dims.pop())
        _prefill_pool_layout_cache = layout
        return layout, PrefillPoolLayoutOutcome(_prefill_pool_layout_cache)

    def _replace_prefix_lookup_hits(
        self, ctx: PrefixLookupReplacementContext, seqs, prefix_states,
        chain_tokens, retain=frozenset(), restore_boundaries=None,
    ) -> None:
        """Release each cross-wave lookup hit; a prompt starts at its chain end.

        A serve-group follower plans the same wave as its leader but holds no
        lookup of its own — the leader owns every coordinator attachment and
        mirrors the state afterwards — so a missing entry is its normal case and
        leaves nothing to release.

        ``retain`` names the wave indices whose attachment must SURVIVE this
        call (M3 Slice 3: a materialized prefix is read out of the prefix
        cache's own resident pages for the whole wave, and that attachment is
        what keeps them resident; a computed segment needs no such protection
        because the wave publishes it afresh). The handle moves into the
        sequence's retained-handle tuple, so the one release lane every
        sequence leaves through frees it exactly once.

        ``restore_boundaries`` maps the wave indices whose trajectory frontier
        the plan materialized to that boundary: the row's restore decision,
        carried on its state as ``trajectory_restore_boundary``. Every other
        row gets 0, i.e. no restore.

        The per-sequence prefix state has ONE owner: the new state goes in
        through ``PrefixReuseState.install_state``, the owner's own method and
        the one the pre-move body called, reached through the context. The
        caller's ``prefix_states`` map is its own object, mutated in place
        exactly as before.
        """
        from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

        restores = restore_boundaries or {}
        for index, (seq, end) in enumerate(zip(seqs, chain_tokens)):
            old = prefix_states.get(seq.global_idx)
            handle = 0 if old is None else int(old.attachment_handle)
            if handle and index not in retain:
                ctx.prefix_coordinator.release_attachment(handle)
                handle = 0
            restore = int(restores.get(index, 0))
            if restore and restore != int(end):
                raise RuntimeError(
                    f"Rank {ctx.rank}: sequence {int(seq.global_idx)} is "
                    f"planned to restore at token {restore} but its compute "
                    f"starts at {int(end)}"
                )
            state = PrefixCacheSequenceState(
                lookup_result=None,
                attached_tokens=end,
                compute_cached_tokens=end,
                commit_attachment_handles=(handle,) if handle else (),
                trajectory_restore_boundary=restore,
            )
            prefix_states[seq.global_idx] = state
            ctx.prefix.install_state(seq.global_idx, state)

    def _settle_trajectory_restore_plan(
        self, ctx: TrajectoryRestoreSettleContext, seqs, drops, default_reason,
    ) -> None:
        """Decline, at plan time, every live attachment the plan does not restore.

        Runs once at the end of every wave plan, on every return path, over
        the wave's sequences in wave order. An attachment whose row carries a
        ``trajectory_restore_boundary`` is the plan's to restore and stays; any
        other is consumed HERE with ``not_planned`` and the reason the plan
        dropped it (``drops``: wave index -> reason; ``default_reason``
        otherwise), so it never reaches the restore seam and its reference is
        released exactly once. Only the rank holding attachments (the
        host-KV leader) has anything to do; a follower's map is empty.

        The live attachment map belongs to the trajectory store and the prefix
        states to the prefix-reuse owner; both are reached through the context.
        The consumed attachment is removed from the store's own map exactly as
        the pre-move body removed it -- no worker attribute is written here, so
        this operation declares no outcome.
        """
        if not ctx.traj.trajectory_attachments:
            return
        from batchgen.prefix_reuse.trajectory_restore import DECLINE_NOT_PLANNED

        restorer = ctx.traj.trajectory_restorer
        for index, seq in enumerate(seqs):
            if seq is None:
                continue
            global_id = int(seq.global_idx)
            attachment = ctx.traj.trajectory_attachments.get(global_id)
            if attachment is None:
                continue
            state = ctx.prefix.prefix_sequence_states.get(global_id)
            planned = 0 if state is None else int(state.trajectory_restore_boundary)
            if planned:
                if planned != int(attachment.boundary_tokens):
                    raise RuntimeError(
                        f"Rank {ctx.rank}: sequence {global_id} is planned to "
                        f"restore at token {planned} but its live frontier is "
                        f"at {int(attachment.boundary_tokens)}"
                    )
                continue
            if restorer is None:
                raise RuntimeError(
                    f"Rank {ctx.rank}: sequence {global_id} holds a live "
                    "trajectory attachment but this rank has no restorer"
                )
            ctx.traj.pop_attachment(global_id)
            restorer.decline(
                attachment,
                reason=DECLINE_NOT_PLANNED,
                detail=f"at plan time: {drops.get(index, default_reason)}",
            )

    def _prefill_pool_segment_host_pages(
        self, ctx: PrefillPoolWaveContext,
    ) -> int:
        """Host pages this wave allocates for its segments.

        A materialized segment is excluded: its pages are the frontier's,
        already allocated and retained by the wave that computed it.
        """
        wave = ctx._prefill_pool_wave
        if wave is None:
            return 0
        return sum(
            seg.tokens for seg in wave.computed_segments()
        ) // wave.page_tokens

    def _allocate_prefill_pool_host_pages(
        self, ctx: PrefillPoolHostPageContext, host_views, prefix_states, *,
        _next_pool_segment_sid: Callable[[], int],
        _prefill_pool_segment_host_pages: Callable[[], int],
    ) -> None:
        """One Host copy per pooled segment; members attach their chain of them.

        No worker attribute is written, so this operation declares no
        outcome: the prefix-reuse owner installs the replaced state and
        records the member references through its own methods, reached through
        the context, and the caller's ``prefix_states`` map is its own object,
        mutated in place exactly as before. The segment-id allocator is handed
        on as a CALLABLE, which is what the pre-move body handed on -- the
        allocation helper calls it once per segment.
        """
        from batchgen.prefix_reuse.wave_runtime import allocate_segment_host_pages

        wave = ctx._prefill_pool_wave
        allocated = allocate_segment_host_pages(
            wave, host_views, _next_pool_segment_sid
        )
        if allocated != _prefill_pool_segment_host_pages():
            raise RuntimeError(
                f"pool segments got {allocated} Host pages, planned "
                f"{_prefill_pool_segment_host_pages()}"
            )
        for index, global_id in enumerate(wave.global_ids):
            if not wave.chains[index]:
                continue
            state = replace(
                prefix_states[global_id],
                planned_shared_page_ids={
                    group_id: tuple(pages)
                    for group_id, pages in wave.chain_host_pages(index).items()
                },
            )
            prefix_states[global_id] = state
            # ``install_state`` of the replaced value, not a dedicated
            # replace-setter: the call site needs the replaced state anyway
            # for its wave-local ``prefix_states`` map, so the owner would
            # otherwise duplicate the ``replace`` the caller already did.
            ctx.prefix.install_state(global_id, state)
            # A segment's Host pages live until its last member releases. A
            # materialized segment has no pseudo sequence to refcount: its
            # pages are the prefix cache's, kept by this sequence's own
            # attachment and released with it.
            sids = tuple(
                wave.segment_sids[seg]
                for seg in wave.chains[index]
                if seg not in wave.materialized
            )
            ctx.prefix.add_pool_member_refs(global_id, sids)

    def _materialized_segment_loader(
        self, ctx: MaterializedSegmentStagingContext, wave, *,
        _host_views_by_group: Callable,
    ):
        """Staging for this wave's loads, or None when it materializes none.

        One loader per prefix-cache KV group, keyed by group id. Group 0 is the
        primary region's MLA latent, which the model expands. A dual-region
        (DSA) model adds group 1, the page-split FP8 indexer keys: those pages
        ARE the index keys, so they are read back and dequantized rather than
        reconstructed, and they are cut at the same page boundaries as the
        latent so the two slab streams pair up one for one.

        The index-key carrier is a sibling that reads NO worker state, so it is
        called on the engine directly: a worker delegator would add nothing to
        it, the same reason D7.1's page dims call the PSM layout with their own
        context. The Host views arrive as the worker delegator the pre-move
        body called.
        """
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
            build_gpu_kv_config_aux,
        )
        from batchgen.prefix_reuse.pool_materialize import (
            DEFAULT_SLAB_BYTES,
            MaterializedSegmentLoader,
            PageSplitIndexKeyLoader,
        )

        if not wave.materialized:
            return None
        views = _host_views_by_group()
        if sorted(views) not in ([0], [0, 1]):
            raise RuntimeError(
                "materializing a prefix needs the primary Host KV region "
                "(group 0) alone or beside the DSA indexer region (group 1), "
                f"this model has groups {sorted(views)}"
            )
        geometry = build_gpu_kv_config(
            ctx.huggingface_ckpt_name, [int(wave.page_tokens)]
        )
        primary = MaterializedSegmentLoader(
            worker_view=views[0],
            num_layers=int(geometry.num_layers),
            page_tokens=int(wave.page_tokens),
            latent_dim=int(geometry.num_k_heads) * int(geometry.k_head_dim),
            dtype=geometry.kv_dtype,
            device=ctx.torch_device,
            max_slab_bytes=DEFAULT_SLAB_BYTES,
        )
        loaders = {0: primary}
        if 1 in views:
            aux_geometry = build_gpu_kv_config_aux(
                ctx.huggingface_ckpt_name, [int(wave.page_tokens)]
            )
            if aux_geometry is None:
                raise RuntimeError(
                    "this model has a second Host KV region but no DSA "
                    "indexer profile, so the auxiliary pages cannot be read "
                    "back as index keys"
                )
            expected_aux_layers = (
                len(wave.pool.indexer_row)
                if getattr(wave, "pool", None) is not None
                and getattr(wave.pool, "indexer_row", None)
                else int(geometry.num_layers)
            )
            if int(aux_geometry.num_layers) != expected_aux_layers:
                raise RuntimeError(
                    "the DSA indexer region keeps "
                    f"{int(aux_geometry.num_layers)} row(s) against the "
                    f"expected {expected_aux_layers} pool indexer row(s); a prefix "
                    "load addresses the auxiliary region in pool-row order"
                )
            loaders[1] = PageSplitIndexKeyLoader(
                worker_view=views[1],
                num_layers=int(aux_geometry.num_layers),
                page_tokens=int(wave.page_tokens),
                carrier_bytes=self._prefix_pool_index_key_carrier(aux_geometry),
                slab_pages=primary.slab_pages,
                dtype=geometry.kv_dtype,
                device=ctx.torch_device,
            )
        logging.info(
            "[PREFIX_POOL] Rank %s stages %d materialized segment(s) through "
            "%d B of device staging (%d Host page(s) per slab, groups %s)",
            ctx.rank, len(wave.materialized),
            sum(loader.staging_bytes for loader in loaders.values()),
            primary.slab_pages, sorted(loaders),
        )
        return loaders

    def _prefix_pool_index_key_carrier(self, aux_geometry) -> int:
        """Bytes per token in the auxiliary region, scale bytes included.

        A page-split FP8 region declares ``k_head_dim`` in BYTES per token (the
        e4m3 data bytes plus one fp32 scale); the loader turns that into the
        key width through the layout's own statement. An AoS indexer region
        declares ELEMENTS and carries no scale, so reading it as page-split
        bytes would silently reinterpret every key: refused here.

        It takes NO context: both values it reads come off the geometry it is
        given, so there is no worker state to snapshot and an empty context
        would claim otherwise. Its delegator resolves nothing for it either.
        """
        if aux_geometry.kv_dtype is not torch.float8_e4m3fn:
            raise RuntimeError(
                "loading a cached prefix's index keys needs the page-split "
                f"FP8 indexer region, got {aux_geometry.kv_dtype}"
            )
        return int(aux_geometry.k_head_dim)

    def _materialized_pool_index_key_layers(
        self, ctx: MaterializedIndexKeyLayersContext, pool,
    ):
        """The attention layers that materialize INDEX KEYS, in pool-row order.

        The same assertion the latent walk makes, against the pool's indexer
        rows: the n-th index-key-materializing layer must be indexer row n,
        because the auxiliary Host region keeps one dense row per DSA layer in
        engine order and the load addresses it by that one index. A model whose
        two orders disagree would load every layer's prefix keys into the wrong
        row and the suffix would select plausible keys from the wrong depth.

        Its own context rather than the pool layout's: that one also carries
        the layout cache, which the pre-move body read with a ``getattr``
        default, and sharing it would make this walk's delegator resolve an
        attribute a worker need not have. Nothing is written here.
        """
        rows = getattr(pool, "indexer_row", None) if pool is not None else None
        if not rows:
            raise RuntimeError(
                "a materialized DSA prefix needs the pool's indexer rows"
            )
        layers = []
        for engine_layer, decoder_layer in enumerate(ctx.model.model.layers):
            attn = decoder_layer.self_attn
            if not hasattr(attn, "materialize_pool_segment_index_keys"):
                continue
            row = rows.get(engine_layer)
            if row is None:
                raise RuntimeError(
                    f"engine layer {engine_layer} materializes index keys but "
                    "has no prefix-pool indexer row"
                )
            if row != len(layers):
                raise RuntimeError(
                    f"engine layer {engine_layer} is pool indexer row {row} "
                    f"but the {len(layers)}th index-key materializing layer; "
                    "the pool and Host orders must agree for a prefix load"
                )
            layers.append(attn)
        if len(layers) != len(rows):
            raise RuntimeError(
                f"{len(layers)} layer(s) materialize index keys against "
                f"{len(rows)} pool indexer row(s)"
            )
        return layers

    def _load_materialized_segments(
        self, ctx: MaterializedSegmentLoadContext, wave, rows, loaders, *,
        _materialized_pool_layers: Callable,
        _materialized_pool_index_key_layers: Callable,
    ) -> int:
        """Fill this chunk's loaded segments BEFORE its forward reads them.

        Per slab: one H2D per KV group of the committed prefix across every
        layer, waited on, then each layer writes its own slab into the pool
        slots that layer's row would have written. The primary region holds the
        MLA latent, which the model expands through its own projection; a DSA
        model's auxiliary region holds the index keys themselves, which are
        dequantized from their page-split FP8 bytes and written as keys. Both
        regions carry the SAME segment pages in the same order, so the slabs
        pair up and one window of pool slots receives both. Returns the number
        of tokens loaded, for the wave's metrics.

        Nothing on the load path moves. The H2D and the wait that makes its
        bytes visible are the loader's own, inside ``slabs``: this body
        creates one slab generator per KV group, in group order, and consumes
        them in lockstep through ``zip``, which is what drives those waits. So
        the generator creation, the ``zip`` and every write inside it stay in
        their pre-move order and count, and the body writes no worker
        attribute, so it declares no outcome. The index-key walk arrives as
        the worker delegator the pre-move body called (its read set is the
        model, which this context does not carry) and the latent walk as the
        worker's own model-state seam method of that name.
        """
        if not rows.materialized:
            return 0
        if not loaders:
            raise RuntimeError(
                f"Rank {ctx.rank}: this chunk loads "
                f"{len(rows.materialized)} materialized segment(s) with no "
                "staging; the wave was built without a loader"
            )
        layers = _materialized_pool_layers()
        key_layers = (
            _materialized_pool_index_key_layers(wave.pool)
            if 1 in loaders else ()
        )
        loaded = 0
        for stage in rows.materialized:
            pages_by_group = wave.segment_host_pages.get(stage.segment_id)
            if not pages_by_group:
                raise RuntimeError(
                    f"Rank {ctx.rank}: materialized segment "
                    f"{stage.segment_id} names no Host page to load from"
                )
            if sorted(pages_by_group) != sorted(loaders):
                raise RuntimeError(
                    f"Rank {ctx.rank}: materialized segment "
                    f"{stage.segment_id} names Host pages in groups "
                    f"{sorted(pages_by_group)}, this model loads groups "
                    f"{sorted(loaders)}"
                )
            pages = pages_by_group[0]
            streams = [
                loaders[group].slabs(
                    host_page_ids=pages_by_group[group],
                    tokens=int(stage.tokens),
                )
                for group in sorted(loaders)
            ]
            for slabs in zip(*streams):
                latent_slab = slabs[0]
                window = stage.slots[
                    latent_slab.token_start:
                    latent_slab.token_start + latent_slab.tokens
                ]
                for physical, attn in enumerate(layers):
                    attn.materialize_pool_segment(
                        latent=latent_slab.latent[physical], slots=window
                    )
                for key_slab in slabs[1:]:
                    if (
                        key_slab.token_start != latent_slab.token_start
                        or key_slab.tokens != latent_slab.tokens
                    ):
                        raise RuntimeError(
                            f"Rank {ctx.rank}: materialized segment "
                            f"{stage.segment_id} loaded index keys for "
                            f"[{key_slab.token_start}, {key_slab.tokens}) "
                            f"against a latent slab of "
                            f"[{latent_slab.token_start}, "
                            f"{latent_slab.tokens})"
                        )
                    for physical, attn in enumerate(key_layers):
                        attn.materialize_pool_segment_index_keys(
                            index_keys=key_slab.keys[physical], slots=window
                        )
                loaded += int(latent_slab.tokens)
            logging.info(
                "[PREFIX_POOL] Rank %s loaded materialized segment %s: %d "
                "token(s) over %d Host page(s) per region into %d pool "
                "page(s), groups %s",
                ctx.rank, stage.segment_id, int(stage.tokens), len(pages),
                len(stage.pages), sorted(loaders),
            )
        return loaded

    def _pool_probe_debug(self, ctx: PoolProbeContext, wave):
        """The probe keys this wave armed, or None. Read ONCE per wave.

        The four pooled probes (epilogue trace, offload byte check, kernel dump,
        pad poison) are armed through the server's debug state, which the wave
        adopted at its start, so an operator arms a probe against a server
        that is already up.

        Off is the production path and has to cost nothing measurable: an
        empty debug state costs one attribute read, the answer is cached on
        the wave, and the result dict is not created until a probe key is
        actually found. Each probe's own setup then imports its module only
        after this returned non-None.

        The two cached answers are written onto the WAVE the caller passed, in
        place: they are the wave's own fields, not worker attributes, so this
        stage needs no outcome for them.
        """

        if wave.probe_debug_read:
            return wave.probe_debug
        armed = None
        server_debug = ctx._phase_prefill_debug
        if server_debug:
            for key in _POOL_PROBE_DEBUG_KEYS:
                value = server_debug.get(key)
                if value is not None:
                    if armed is None:
                        armed = {}
                    armed[key] = value
        wave.probe_debug = armed
        wave.probe_debug_read = True
        return armed

    def _new_pool_epilogue_tracer(self, ctx: PoolProbeContext, wave):
        """Server-level ``debug_state.prefix_pool_epilogue_trace``.

        Same seam as ``prefix_pool_offload_check`` and the kernel dump: the
        key is read from the debug state the wave adopted. Traces the only stretch of the
        pooled path the local oracles and the GPU replays never reached - the
        tail-row gather, the streamed-SP8 shard reassembly and the row ->
        wave index -> uuid -> sequence pairing that carries a hidden state to
        sampling. Returns None when the batch did not ask.

        The flag check comes BEFORE the import: on a production wave
        ``_pool_probe_debug`` has already answered None and this method touches
        nothing else. A malformed flag value is a diagnostics failure, not a
        serving failure, so it leaves a ``probe_error`` line and no tracer.

        The probe read is a sibling with the SAME context, so it is called
        with this one instead of through the worker delegator. The setup
        closure captures only ``debug`` (the dict the wave cached) and this
        frozen context, never the worker, and what it returns is the tracer
        ``tracer_from_debug`` built, which holds neither.
        """
        debug = self._pool_probe_debug(ctx, wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.epilogue_trace import tracer_from_debug
        from batchgen.prefix_reuse.probe_guard import run_probe

        tracer = run_probe(
            "epilogue_trace.setup",
            lambda: tracer_from_debug(debug, rank=ctx.rank, path="pool"),
            rank=ctx.rank,
        )
        if tracer is None:
            return None
        logging.info(
            "[EPILOGUE_TRACE] rank=%s armed path=pool: members=%s segments=%s "
            "chunks=%s probe_token=%s",
            ctx.rank,
            len(wave.uuids),
            len(wave.plan.segments),
            len(wave.plan.chunks),
            tracer.probe_token,
        )
        return tracer

    def _record_unsharded_epilogue_gather(
        self, ctx: UnshardedEpilogueGatherContext, tracer, selected, *,
        num_global_rows,
    ) -> None:
        """Hand-write the gather record for a path with NO sharded gather.

        Both prefill paths have a branch where the parallel manager exposes no
        ``gather_prefill_last_token_hidden`` at all, so this rank holds every
        row and the gather-side facts are trivially ``tp=0/1, owned=all``. That
        is the ONLY record a caller may write itself, and
        ``record_unsharded_gather`` asserts the premise against the manager
        rather than taking the branch's word for it - the alternative is a
        trace that reports a broken multi-rank gather as healthy, which is the
        one failure an acceptance probe must never have.

        Where a gather DOES exist the tracer goes into it (``trace=``) and the
        record is written from inside, with the real shard and owned mask.

        Its OWN context, not the probe one the three recorders share: this
        operation never reads the probe state (its caller already holds the
        tracer) and it does read the parallel manager, which the probe context
        does not carry. Nothing is written through the seam -- the record goes
        onto the caller's tracer -- so this declares no outcome, and the
        closure captures the caller's tracer, the caller's rows and this
        frozen context.
        """

        from batchgen.prefix_reuse.epilogue_trace import record_unsharded_gather
        from batchgen.prefix_reuse.probe_guard import run_probe

        run_probe(
            "epilogue_trace.gather_unsharded",
            lambda: record_unsharded_gather(
                tracer,
                selected,
                num_global_rows=num_global_rows,
                manager=ctx.parallel_manager,
            ),
            rank=ctx.rank,
        )

    def _new_pool_kernel_dump_recorder(self, ctx: PoolProbeContext, wave):
        """Server-level ``debug_state.prefix_pool_dump_kernel_args``.

        Same seam as ``prefix_pool_offload_check``: the key is read from the
        debug state the wave adopted. The value is the mode, ``"sync"`` or
        ``"nosync"`` - with ``sync`` the probe synchronizes before reading the
        pool back, so a corruption that only survives ``nosync`` is a
        write->attend ordering race. ``prefix_pool_dump_dir`` names the parent
        directory (default /dev/shm). Returns None when the batch did not ask.

        The flag check comes BEFORE the import, and the whole setup - mode
        parse, directory resolution, the recorder's own ``makedirs`` - is
        guarded: an undumpable directory must cost the dump, not the wave.

        The probe read is a sibling with the SAME context, so it is called
        with this one. None of the three setup closures captures the worker:
        they hold ``debug``, the two parsed locals, the caller's wave and this
        frozen context, and the recorder that comes back carries only the
        rank, the mode, the directory, the page tokens and a copy of the
        wave's global ids.
        """
        debug = self._pool_probe_debug(ctx, wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.kernel_dump import (
            DEBUG_FLAG as _POOL_DUMP_FLAG,
            DUMP_DIR_FLAG as _POOL_DUMP_DIR_FLAG,
            PoolKernelDumpRecorder,
            dump_directory,
            parse_dump_mode,
        )
        from batchgen.prefix_reuse.probe_guard import run_probe

        mode = run_probe(
            "kernel_dump.setup",
            lambda: parse_dump_mode(debug.get(_POOL_DUMP_FLAG)),
            rank=ctx.rank,
        )
        if mode is None:
            return None
        directory = run_probe(
            "kernel_dump.setup",
            lambda: dump_directory(debug.get(_POOL_DUMP_DIR_FLAG), ctx.rank),
            rank=ctx.rank,
        )
        if directory is None:
            return None
        logging.info(
            "[PREFIX_POOL_KERNEL_DUMP] rank=%s mode=%s dir=%s members=%s "
            "segments=%s page_tokens=%s",
            ctx.rank,
            mode,
            directory,
            len(wave.uuids),
            len(wave.plan.segments),
            wave.page_tokens,
        )
        return run_probe(
            "kernel_dump.setup",
            lambda: PoolKernelDumpRecorder(
                rank=ctx.rank,
                mode=mode,
                directory=directory,
                page_tokens=wave.page_tokens,
                global_ids=list(wave.global_ids),
            ),
            rank=ctx.rank,
        )

    def _pool_pad_poison_enabled(
        self, ctx: PoolProbeContext, wave, *,
        _debug_flag_enabled: Callable[[object], bool],
    ) -> bool:
        """Server-level ``debug_state.prefix_pool_pad_poison``.

        Read through the same seam as ``prefix_pool_offload_check``: the key
        is part of the debug state the wave adopted, so an operator arms the
        probe against a server that is already up. False when it is not set, which
        leaves the packed page table byte-identical to the default.

        The flag check comes BEFORE the import: on a production wave
        ``_pool_probe_debug`` has already answered None.

        The probe read is a sibling with the SAME context, so it is called
        with this one instead of through the worker delegator.
        """
        debug = self._pool_probe_debug(ctx, wave)
        if debug is None:
            return False
        from batchgen.prefix_reuse.executor import PAD_POISON_DEBUG_FLAG

        if not _debug_flag_enabled(debug.get(PAD_POISON_DEBUG_FLAG)):
            return False
        logging.info(
            "[PREFIX_POOL_PAD_POISON] rank=%s padding each page-table row "
            "with its own last page: members=%s segments=%s",
            ctx.rank,
            len(wave.uuids),
            len(wave.plan.segments),
        )
        return True

    def _new_pool_offload_check_recorder(
        self, ctx: PoolProbeContext, wave, *,
        _debug_flag_enabled: Callable[[object], bool],
    ):
        """Server-level ``debug_state.prefix_pool_offload_check``.

        The key is part of the debug state the wave adopted, so an operator
        arms the check against a server that is already up and no env var
        exists for it. Returns None
        when the batch did not ask, which is what keeps the check free.

        The flag check comes BEFORE the import: on a production wave
        ``_pool_probe_debug`` has already answered None.

        The probe read is a sibling with the SAME context, so it is called
        with this one; the flag reader is the worker's own method of that
        name, which is what the pre-move body called and what the pad-poison
        predicate already takes. The setup closure captures the caller's wave
        and this frozen context, and the recorder it returns carries the rank
        and the page tokens only.
        """
        debug = self._pool_probe_debug(ctx, wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.offload_check import (
            DEBUG_FLAG as _POOL_OFFLOAD_CHECK_FLAG,
            PoolOffloadCheckRecorder,
        )

        if not _debug_flag_enabled(debug.get(_POOL_OFFLOAD_CHECK_FLAG)):
            return None
        logging.info(
            "[PREFIX_POOL_OFFLOAD_CHECK] rank=%s arming byte-equality check: "
            "members=%s segments=%s page_tokens=%s",
            ctx.rank,
            len(wave.uuids),
            len(wave.plan.segments),
            wave.page_tokens,
        )
        from batchgen.prefix_reuse.probe_guard import run_probe

        return run_probe(
            "offload_check.setup",
            lambda: PoolOffloadCheckRecorder(
                rank=ctx.rank, page_tokens=wave.page_tokens
            ),
            rank=ctx.rank,
        )

    def _finish_prefill_pool_wave(
        self, ctx: PrefillPoolWaveFinishContext, *,
        _owns_host_kv: Callable[[object], bool],
        _host_views_by_group: Callable[[], dict],
    ) -> PrefillPoolWaveFinishOutcome:
        """After every D2H retired: publish the segments, pin members to them.

        The Host pages and the prefix-cache nodes are the serve group's leader's,
        so only the leader commits and attaches. A follower computed rows into
        the leader's pages and has nothing to publish: it drops the page-table
        record it mirrored for the pseudo sequences and keeps the mirrored prefix
        state. The leader's member refcount is what keeps those pages alive.

        The one worker attribute this body touches is the planned wave, and it
        CLEARS it: the pre-move statements assigned ``None`` twice, once
        before the publication and once in the ``finally`` that covers it, and
        both travel back in :class:`PrefillPoolWaveFinishOutcome` as a local
        of the attribute's own name. The "no wave in flight" exit leaves the
        field at the sentinel, which is why ``None`` could not be the
        sentinel. On a publication that RAISES, the clear is lost: the
        exception leaves this frame before the delegator can apply it. Every
        call site has no ``except`` handler above it (``generate`` ->
        ``generate_persistent``, which the worker main loop catches only to
        classify the process teardown), and every reader of the attribute is
        on the prefill path that same exception ends, so no caller observes
        the stale handle.

        Neither collaborator shares this read set -- the host-KV ownership
        predicate is the worker's leadership test and the view map is rebuilt
        per phase -- so both arrive as the worker delegators the pre-move body
        called, and the view map is asked twice exactly as it was.
        """
        wave = ctx._prefill_pool_wave
        if wave is None:
            return PrefillPoolWaveFinishOutcome()
        _prefill_pool_wave = None
        if not all(
            _owns_host_kv(ctx.pool.get_sequence(uuid))
            for uuid in wave.uuids
        ):
            for view in _host_views_by_group().values():
                view.unregister_sequences(list(wave.segment_sids.values()))
            return PrefillPoolWaveFinishOutcome(_prefill_pool_wave)
        from batchgen.prefix_reuse.wave_runtime import (
            attach_pool_members,
            commit_pool_segments,
        )

        runtime = ctx.prefix_runtime
        try:
            segment_handles = commit_pool_segments(
                wave,
                coordinator=ctx.prefix_coordinator,
                worker_views_by_group=_host_views_by_group(),
                namespace_digest=runtime.namespace_digest,
                publish_boundary_tokens=runtime.publish_boundary_tokens,
                max_scan_nodes=runtime.max_nodes,
            )
            try:
                member_handles = attach_pool_members(
                    wave,
                    coordinator=ctx.prefix_coordinator,
                    namespace_digest=runtime.namespace_digest,
                )
            finally:
                for handle in segment_handles:
                    ctx.prefix_coordinator.release_attachment(handle)
            for index, handle in member_handles.items():
                global_id = wave.global_ids[index]
                ctx.prefix.append_commit_handle(global_id, handle)
        finally:
            # Success or failure, the wave object is done. Segment Host pages
            # stay tracked in _pool_sid_members/_pool_member_sids, so after a
            # failed commit/attach the per-member release lane still frees and
            # unregisters every pseudo-sid.
            _prefill_pool_wave = None
        return PrefillPoolWaveFinishOutcome(_prefill_pool_wave)


    def prefill(
        self, ctx: PrefillBatchForwardContext, batch: list[int], *,
        _bind_prefill_host_views: Callable[[], None],
        _prepare_model_attention_for_phase: Callable[[str], None],
        _trajectory_tokens: Callable[..., torch.Tensor],
        feed_watchdog: Callable[[], None],
        _bind_prefill_step_metadata: Callable[[object], None],
        _bind_prefill_step_batch: Callable[[object], None],
        _select_tokens: Callable[..., torch.Tensor],
        _append_trajectory_batch: Callable[..., None],
        _should_stop_at_eos: Callable[..., bool],
    ):
        """
        Handle the prefill for a batch.
        batch: list of local indices

        The padded forward, converted in D7.5: it reads the launch identity,
        the model and its config, the micro-batch size, the sequence pool and
        the weight-copy pipeline from :class:`PrefillBatchForwardContext`, and
        every worker method it called arrives as a keyword-only collaborator.
        The ONE attribute store it makes -- the family branch clearing the
        model wrapper's attention-2 flag -- is an in-place mutation of the
        model the context carries, so the stage declares no outcome. The
        host-sync pair is untouched: the single device copy stays outside the
        write-back loop and the per-row ``.item()`` stays inside it.
        """
        # Bind the attention wrappers' host_paged_kv_worker_view_aux BEFORE the decoder
        # loop. Without this binding, GLM-5's prefill indexer-K offload at
        # wrappers.py:_offload_prepacked_indexer_kv silently early-returns
        # (host_paged_kv_worker_view_aux is None), so the aux cache is never
        # populated for prompt tokens and any later decode past 2048 tokens
        # reads unwritten aux pages.
        # Prefill offloads KV directly to host via host_paged_kv_worker_view_aux;
        # it does NOT use the GPU paged KV manager. Binding host_*_aux here
        # ensures `_offload_prepacked_indexer_kv` actually pushes indexer K to
        # the host aux cache instead of early-returning on a None view.
        _bind_prefill_host_views()

        _prepare_model_attention_for_phase("prefill")

        # Dynamic padding: find max length within THIS batch, not global max
        # This is critical for long-tailed distributions
        batch_seq_lengths = []
        for query_idx in batch:
            uuid = ctx.local_to_uuid[query_idx]
            seq = ctx.pool.get_sequence(uuid)
            batch_seq_lengths.append(int(seq.prompt_length))
        batch_max_len = max(batch_seq_lengths)

        # Pad each sequence to batch_max_len and construct attention masks on-the-fly
        padded_input_ids = []
        padded_attention_masks = []
        for query_idx in batch:
            uuid = ctx.local_to_uuid[query_idx]
            seq = ctx.pool.get_sequence(uuid)
            prompt_len = seq.prompt_length
            seq_input_ids = _trajectory_tokens(
                seq, length=prompt_len, dtype=torch.int64
            ).view(1, -1)
            seq_len = seq_input_ids.shape[1]

            # Construct attention mask from prompt_length (1s for valid tokens, 0s for padding)
            seq_attention_mask = torch.zeros((1, seq_len), dtype=torch.int64)
            seq_attention_mask[0, :prompt_len] = 1

            if seq_len < batch_max_len:
                # Pad with zeros (left-aligned tokens, right-padded)
                pad_len = batch_max_len - seq_len
                seq_input_ids = torch.cat([
                    seq_input_ids,
                    torch.zeros((1, pad_len), dtype=seq_input_ids.dtype)
                ], dim=1)
                seq_attention_mask = torch.cat([
                    seq_attention_mask,
                    torch.zeros((1, pad_len), dtype=seq_attention_mask.dtype)
                ], dim=1)

            padded_input_ids.append(seq_input_ids)
            padded_attention_masks.append(seq_attention_mask)

        input_ids = torch.cat(padded_input_ids, dim=0)
        attention_masks = torch.cat(padded_attention_masks, dim=0)

        num_prefill_micro_batches = math.ceil(
            len(batch) / ctx.engine_config.Module_Batching_Config.MoE_prefill_micro_batch_size
        )
        prefill_micro_batch_input_ids = torch.split(
            input_ids,
            ctx.engine_config.Module_Batching_Config.MoE_prefill_micro_batch_size,
        )
        prefill_micro_batch_attention_masks = torch.split(
            attention_masks,
            ctx.engine_config.Module_Batching_Config.MoE_prefill_micro_batch_size,
        )
        if ctx.rank == 0:
            logging.info(f"Number of prefill micro batches: {num_prefill_micro_batches}")

        cur_batch_start = 0
        output_tokens = []

        with ctx._weight_passes.scope("prefill"):
            for micro_batch_idx in tqdm(range(num_prefill_micro_batches), desc="Prefill Micro Batch"):
                # Feed watchdog during long prefill operations
                feed_watchdog()
                ctx._weight_passes.begin(
                    carry=micro_batch_idx + 1 < num_prefill_micro_batches
                )

                with torch.inference_mode():
                    _bind_prefill_step_metadata(
                        prefill_micro_batch_attention_masks[micro_batch_idx]
                    )

                    cur_batch_size = prefill_micro_batch_input_ids[micro_batch_idx].shape[0]
                    cur_batch_local = batch[cur_batch_start : cur_batch_start + cur_batch_size]

                    # Pass local indices - the C++ layer handles rank offset internally
                    _bind_prefill_step_batch(cur_batch_local)

                    cur_batch_start += cur_batch_size
                    assert len(cur_batch_local) == cur_batch_size

                    outputs = ctx.model(
                        prefill_micro_batch_input_ids[micro_batch_idx].to(ctx.torch_device, dtype=torch.int64),
                        attention_mask=prefill_micro_batch_attention_masks[micro_batch_idx].to(ctx.torch_device),
                        use_cache=False,
                    )
                    cur_batch_sequences = [
                        ctx.pool.get_sequence(ctx.local_to_uuid[local_idx])
                        for local_idx in cur_batch_local
                    ]
                    new_tokens = _select_tokens(outputs.logits[:, -1, :], cur_batch_sequences)
                    ctx._weight_passes.end()
                    output_tokens.append(new_tokens)

        new_tokens = torch.cat(output_tokens, dim=0)

        # Update sequence state after prefill
        # For evicted re-entry: first new token goes at decoded_length offset (not 0)
        # For fresh sequences: decoded_length is 0, so offset is 0 (same as before)
        new_tokens_cpu = new_tokens.cpu()
        _append_trajectory_batch(batch, new_tokens_cpu)
        for i, local_idx in enumerate(batch):
            uuid = ctx.local_to_uuid[local_idx]
            seq = ctx.pool.get_sequence(uuid)
            seq.advance_one_token()

            # MODIFIED: Check for EOS respecting ignore_eos flag
            if _should_stop_at_eos(new_tokens_cpu[i].item(), seq):
                seq.eos_reached = True

        return new_tokens

    def _prefill_model_pass(
        self,
        ctx: PrefillModelPassContext,
        input_ids: torch.Tensor,
        tail_rows,
        *,
        lmhead_fp32: bool,
        trace=None,
        layer_probe=None,
        _record_unsharded_epilogue_gather: Callable[..., None],
    ):
        """One prefill model pass: embed -> layers -> depth-mix -> norm ->
        tail gather -> lm_head.

        The ONE model loop both prefill drivers run (step 4 of the three-step
        extraction): ``prefill_prepacked`` drives it once per prepacked
        micro-batch and ``_prefill_prepacked_pool`` once per pooled chunk.
        The drivers keep their own batch assembly, worker->model state
        binding (``_install_prefill_prepack_metadata`` /
        ``_install_prefill_pool_rows``), token selection, trace emission and
        metrics; this pass owns everything between the bound state and the
        logits, and nothing else drives decoder layers for prefill.

        Args:
            input_ids: flat ``[total_tokens]`` int64 token ids, already on
                the device the model runs on.
            tail_rows: index tensor of the rows whose logits the driver
                decodes (one per sequence that ends in this pass), or
                ``None`` for a pooled chunk that computes shared segments
                only -- the layers still run (their KV offloads are the
                product) and the pass returns ``None``.
            lmhead_fp32: the driver's one read of the lm_head FP32 debug
                key. The pooled driver has never read that key and passes
                ``False``; this step is behaviour-preserving, so the
                asymmetry is kept at the call sites, not resolved here.
            trace: epilogue tracer, or ``None``. The gather-side record is
                written from inside the real gather (``trace=``) or by the
                asserted unsharded helper; the drivers keep chunk begin and
                row emission.
            layer_probe: optional observation callback
                ``(layer_idx, decoder_layer, block_residual) -> None`` run
                after every layer; the prepacked driver's env-gated memory
                profile. Observation only -- it must not touch the tensors.
            _record_unsharded_epilogue_gather: the worker's own hand-written
                "no sharded gather" record, the collaborator the single-rank
                arm calls. It has its own read set (the rank and the manager
                it asserts the branch's premise against), so it stays a
                callable instead of widening this context.

        Converted in D7.5: the model it drives and the parallel manager whose
        optional row-shard gather decides the epilogue arm arrive in
        :class:`PrefillModelPassContext`. This body writes no worker attribute
        and makes no host-synchronising call at all -- it is the one body of
        the stage with neither.
        """
        # Models with non-standard inter-layer state (e.g. multi-channel residual
        # carriers or cross-layer shared sparse indexer selection) implement
        # run_prefill_model_pass to keep tail-row slicing before lm_head.
        model_pass = getattr(ctx.model, "run_prefill_model_pass", None)
        if model_pass is not None:
            return model_pass(input_ids, tail_rows, layer_probe=layer_probe)

        # The unsqueeze is a VIEW, so binding only ``hidden_states`` keeps
        # the embedding storage alive exactly as long as layer 0 needs it; a
        # second local pinning that storage for the whole stack cost 1.75 GiB
        # dead across layers 1-92 at S=131,072 / H=7168 / bf16
        # (batchgen_design/model_support/kimi_k3/PREFILL_MEMORY_AUDIT.md
        # section 7, fix 4).
        hidden_states = ctx.model.model.embed_tokens(input_ids).unsqueeze(0)

        # Block Attention Residuals (Kimi-K3): the depth-mix REPLACES the
        # classic residual body, so the per-layer state has to be carried
        # here. Without it every layer sees a zero-width residual and the
        # model runs happily while computing something that is not K3 --
        # wrong text, no error. Mirrors KimiLinearModel.forward
        # (kimi_linear/model.py:880-910), which is the eager reference.
        use_attn_res = getattr(ctx.model.model, "use_attn_residuals", False)
        block_residual = None
        if use_attn_res:
            # Zero-column view of a buffer preallocated for ALL the
            # stack's block boundaries, so the per-boundary `cat` never
            # holds the (S,nb,H) and (S,nb+1,H) tensors at once (12.25
            # GiB at K3's last boundary; PREFILL_MEMORY_AUDIT.md fix 3).
            block_residual = ctx.model.model._new_block_residual(hidden_states)

        for layer_idx, decoder_layer in enumerate(ctx.model.model.layers):
            if use_attn_res:
                hidden_states, block_residual = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    block_residual=block_residual,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                )
                hidden_states = layer_outputs[0]
            if layer_probe is not None:
                layer_probe(layer_idx, decoder_layer, block_residual)

        # Output depth-mix, then norm -- that ORDER is load-bearing
        # (kimi_linear/model.py:904-913). A pooled chunk with no tail rows
        # skips the mix: nothing downstream consumes the mixed hidden state.
        if use_attn_res and tail_rows is not None:
            hidden_dim = hidden_states.shape[2]
            batch_sz, seq_sz = hidden_states.shape[:2]
            hidden_states = ctx.model.model._apply_output_attn_res(
                hidden_states.view(-1, hidden_dim), block_residual
            ).view(batch_sz, seq_sz, hidden_dim)
        if use_attn_res:
            # The pass is over for the residual: the buffer behind the view
            # is model class state and outlives the local, so it is released
            # here rather than left pinned until the next seed
            # (PREFILL_MEMORY_AUDIT.md fix 3).
            block_residual = None
            ctx.model.model._release_block_residual()

        if tail_rows is None:
            return None

        gather_last_token_hidden = getattr(
            ctx.parallel_manager,
            "gather_prefill_last_token_hidden",
            None,
        )
        if gather_last_token_hidden is None:
            # Final norm over the tail rows only: RMSNorm is per-row, so
            # norming the gathered rows equals gathering the normed rows.
            last_token_hidden = ctx.model.model.norm(
                hidden_states[:, tail_rows, :]
            )[0]
            if trace is not None:
                # Genuinely single-rank: this manager has no gather, so
                # the rank holds every row. Asserted inside, not
                # assumed - see _record_unsharded_epilogue_gather.
                _record_unsharded_epilogue_gather(
                    trace,
                    last_token_hidden,
                    num_global_rows=int(input_ids.numel()),
                )
        else:
            # The tracer goes INTO the real gather: under streamed-SP8 this
            # rank holds only a row shard, and the shard bounds, the owned
            # mask and the norms either side of the all-reduce are visible
            # only in there. Writing a tp=0/1 record out here instead would
            # report a broken multi-rank gather as healthy.
            last_token_hidden = gather_last_token_hidden(
                ctx.model.model.norm(hidden_states),
                tail_rows,
                int(input_ids.numel()),
                **(
                    {"trace": trace}
                    if trace is not None
                    else {}
                ),
            )

        # lm_head matmul: BF16 by default (matches HF / SGLang / vLLM).
        # The FP32 cast rides the driver's debug-state read (a debug-state
        # key; no env guard).
        if getattr(ctx.model.lm_head, "tp_size", 1) > 1:
            # vocab-parallel head (K3 TP8): the module all_gathers the
            # full logits; the raw shard weight must not be used here.
            # .forward skips the decode-only pre-hook (``[:, -1, :]``
            # expects [bsz, seq, H]; this input is the gathered [n, H]).
            logits = ctx.model.lm_head.forward(last_token_hidden).float()
        elif lmhead_fp32:
            logits = torch.nn.functional.linear(
                last_token_hidden.float(),
                ctx.model.lm_head.weight.float(),
                ctx.model.lm_head.bias.float() if hasattr(ctx.model.lm_head, 'bias') and ctx.model.lm_head.bias is not None else None
            )
        else:
            logits = torch.nn.functional.linear(
                last_token_hidden,
                ctx.model.lm_head.weight,
                ctx.model.lm_head.bias if hasattr(ctx.model.lm_head, 'bias') and ctx.model.lm_head.bias is not None else None
            ).float()
        return logits

    def prefill_prepacked(
        self, ctx: PrefillPrepackedRunContext, batch: list[int], *,
        token_cap: int,
        _bind_prefill_host_views: Callable[[], None],
        _prefill_prepacked_pool: Callable[[list], torch.Tensor],
        _prepare_model_attention_for_phase: Callable[[str], None],
        _trajectory_tokens: Callable[..., torch.Tensor],
        _plan_prefill_micro_batches: Callable[..., Tuple],
        _debug_flag_enabled: Callable[[object], bool],
        _prefill_profile_debug_key: Callable[[], Optional[str]],
        _prefill_lmhead_fp32_debug_key: Callable[[], Optional[str]],
        feed_watchdog: Callable[[], None],
        _sync_prefill_moe_rank_counts: Callable[..., None],
        _prefix_materialization_kv_config: Callable[[list], object],
        _new_prefill_temporary_gpu_kv_manager: Callable[[object], object],
        _install_prefill_prepack_metadata: Callable[..., None],
        _prefill_model_pass: Callable[..., object],
        _select_tokens: Callable[..., torch.Tensor],
        _retire_prefill_pending_offloads: Callable[..., int],
        _close_prefix_materialization: Callable[..., None],
        _clear_prefill_prefix_materialization: Callable[[], None],
        _emit_prefill_profile_log: Callable[[list], None],
        _reset_prefill_prepack_metadata: Callable[[], None],
        _log_prefill_timing: Callable[[], None],
        _write_prefill_tokens: Callable[..., torch.Tensor],
    ):
        """
        Handle prefill for a batch using prepack optimization.

        Prepack combines multiple shorter sequences into rows to minimize padding waste,
        which is especially beneficial for MLP/MoE layers.

        Args:
            batch: list of local indices

        Converted in D7.6, alone in its stage. The eighteen worker values it
        reads arrive in :class:`PrefillPrepackedRunContext` and the twenty-two
        worker methods it reached through the worker arrive as keyword-only
        collaborators; ``token_cap`` stays the delegator-resolved value it
        already was. Five of the collaborators are model-named
        (``_prefill_deepseek_family_name``, ``_glm5_lmhead_fp32_flag_name``,
        ``_k3_prefill_profile_flag_name``, ``_emit_k3_prefill_profile_log``,
        ``_sync_prefill_moe_rank_counts``) and every model-specific branch here
        is kept exactly as it was: removing them from the worker and the
        engines is a separate phase with its own approved design.

        The shared model pass is the call D7.5 left transitional. That stage
        converted the pass, and this driver kept the direct engine call with
        the pass's context built inline, because routing it through the
        worker's delegator while this body still took the worker would have
        made the engine file name a worker attribute it had never named. Now
        that this body takes a context, the pass arrives as a collaborator
        exactly as in the pooled driver and the inline construction is gone;
        the worker's own delegator builds that context and supplies the
        unsharded-gather recorder, which is why this body no longer names it.
        ``_prefill_prepacked_pool`` keeps the spelling the pre-move body used:
        the worker's same-name delegator.

        The ONE attribute store is the family branch clearing the model
        wrapper's attention-2 flag, an in-place mutation of the model the
        context carries, so the stage declares no outcome. Nothing on the
        synchronisation path moves: the explicit
        ``torch.cuda.current_stream(...).synchronize()`` keeps its statement
        position between the host-forward sample and the GPU-complete sample,
        under no condition, and the body's seven host-pulling calls keep their
        order and their enclosing conditions.
        """
        # Bind the attention wrappers' host_paged_kv_worker_view_aux BEFORE the decoder
        # loop. Without this binding, GLM-5's prefill indexer-K offload at
        # wrappers.py:_offload_prepacked_indexer_kv silently early-returns
        # (host_paged_kv_worker_view_aux is None), so the aux cache is never
        # populated for prompt tokens and any later decode past 2048 tokens
        # reads unwritten aux pages.
        # Prefill offloads KV directly to host via host_paged_kv_worker_view_aux;
        # it does NOT use the GPU paged KV manager. Binding host_*_aux here
        # ensures `_offload_prepacked_indexer_kv` actually pushes indexer K to
        # the host aux cache instead of early-returning on a None view.
        _bind_prefill_host_views()

        if ctx._prefill_pool_wave is not None:
            with ctx._weight_passes.scope("prefill"):
                return _prefill_prepacked_pool(batch)

        _prepare_model_attention_for_phase("prefill")

        # Collect input_ids and attention_masks as lists for prepacking
        input_ids_list = []
        attention_mask_list = []
        seq_lengths = []
        full_seq_lengths = []
        compute_cached_tokens = []
        attached_tokens = []
        prefix_lookup_results = []

        for query_idx in batch:
            uuid = ctx.local_to_uuid[query_idx]
            seq = ctx.pool.get_sequence(uuid)
            # NO truncation: every prompt is tokenized to its OWN length.
            # An earlier `[:, :self.max_input_length]` slice silently dropped
            # the tail of long LongBench prompts when max_input_length was
            # carried over from a smaller earlier admit batch, causing the
            # model to "continue" mid-sentence instead of answering. Bind
            # everything to seq.prompt_length directly.
            L = seq.prompt_length
            prefix_state = ctx.prefix.prefix_sequence_states.get(seq.global_idx)
            compute_cached = (
                prefix_state.compute_cached_tokens
                if prefix_state is not None
                else 0
            )
            attached = (
                prefix_state.attached_tokens
                if prefix_state is not None
                else 0
            )
            query_len = L - compute_cached
            if query_len <= 0:
                raise RuntimeError(
                    "prefix prefill must compute at least one prompt token"
                )
            # Suffix-only prefill: materialize just the uncached span of the
            # trajectory; the cached prefix is attached as resident paged KV.
            input_ids = _trajectory_tokens(
                seq, start=compute_cached, length=query_len, dtype=torch.int64
            ).view(1, -1)
            seq_lengths.append(query_len)
            full_seq_lengths.append(L)
            compute_cached_tokens.append(compute_cached)
            attached_tokens.append(attached)
            prefix_lookup_results.append(
                prefix_state.lookup_result if prefix_state is not None else None
            )

            # Per-seq mask marks the L valid positions for the prepacker.
            # Causal attention is enforced by FA varlen + cu_seqlens.
            attention_mask = torch.zeros_like(input_ids, dtype=torch.int64)
            attention_mask[0, :query_len] = 1

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)

        # Prepack sequences
        # Row capacity is set by planner in config (None = no limit, use max sequence length)
        row_capacity = ctx.engine_config.Module_Batching_Config.prepack_row_capacity
        prepack_meta = prepack_sequences(
            input_ids_list,
            attention_mask_list,
            row_capacity=row_capacity,
            device=ctx.torch_device,
        )

        # Log prepack statistics
        if ctx.rank == 0:
            stats = get_prepack_stats(prepack_meta)
            logging.info(
                f"Prepack stats: {stats['num_sequences']} seqs -> {stats['num_packed_rows']} rows, "
                f"padding saved: {stats['padding_saved']} tokens, "
                f"efficiency: {stats['packing_efficiency']:.2%}"
            )

        # Create flattened tensors for prepacked forward
        # Flatten packed_input_ids to [total_tokens]
        total_tokens = sum(prepack_meta.original_seq_lengths)

        # Extract only valid tokens (non-padding) in order
        packed_input_ids_flat = []
        packed_position_ids_flat = []

        for seq_idx in range(prepack_meta.num_original_sequences):
            row_idx, start_pos = prepack_meta.pack_assignment[seq_idx]
            seq_len = prepack_meta.original_seq_lengths[seq_idx]

            # Extract tokens for this sequence
            seq_input_ids = prepack_meta.packed_input_ids[row_idx, start_pos:start_pos + seq_len]
            packed_input_ids_flat.append(seq_input_ids)

            # Prefix-hit suffixes retain their original absolute positions.
            position_start = compute_cached_tokens[seq_idx]
            packed_position_ids_flat.append(torch.arange(
                position_start,
                position_start + seq_len,
                device=ctx.torch_device,
            ))

        packed_input_ids_flat = torch.cat(packed_input_ids_flat, dim=0)  # [total_tokens]
        packed_position_ids_flat = torch.cat(packed_position_ids_flat, dim=0)  # [total_tokens]

        # Split sequences into micro-batches based on TOKEN count (not sequence count)
        # This prevents OOM when sequences have varying lengths
        # The planner sets the cap per prefill mode; the server's mode picks
        # it, and the worker's delegator hands it over explicitly.
        MAX_TOKENS_PER_MICRO_BATCH = token_cap
        num_sequences = prepack_meta.num_original_sequences
        seq_lengths_list = prepack_meta.original_seq_lengths

        # Create micro-batches bounded by token count, optionally also by sum(L^2)
        # so the per-microbatch attention work (which is O(L^2)) doesn't pile up
        # on one micro-batch when a single very long sequence is present.
        # The planner's token cap is a bound between sequence boundaries.  A
        # single K3 prompt may itself be much larger than that cap, so the
        # ordinary greedy planner cannot split it and would still co-reside two
        # 262K-token sequences in one decoder pass.  That pass allocates the
        # block-attention-residual scratch for *all* rows and exceeded H20 HBM
        # before the first streamed-SP8 expert layer.  K3's KDA/MLA state is
        # persistent per sequence, so keeping each long sequence in its own
        # prepack pass preserves the state contract; it is not a token-axis
        # split pretending to be a resumable model forward.
        micro_batches, l2_cap, _use_single_sequence_mb = (
            _plan_prefill_micro_batches(
                seq_lengths_list, full_seq_lengths, compute_cached_tokens
            )
        )
        total_tokens_all = sum(seq_lengths_list)
        if (
            hasattr(ctx.parallel_manager, "prefill_uses_resident_ep")
            and ctx.parallel_manager.prefill_uses_resident_ep()
        ):
            # Pass counts were aligned across ALL ranks before this call (a
            # rank with no local rows never enters here, so no collective may
            # live in this function); ranks short of the global count pad with
            # collective-only passes afterwards.
            global_passes = ctx._prefill_global_passes
            if global_passes is not None and len(micro_batches) > global_passes:
                raise RuntimeError(
                    "resident-EP prefill planned more micro-batches than the "
                    f"aligned global count: {len(micro_batches)} > {global_passes}"
                )

        if ctx.rank == 0:
            logging.info(
                f"Prepacked prefill: {len(micro_batches)} micro batches, "
                f"{total_tokens_all:,} total tokens, max {MAX_TOKENS_PER_MICRO_BATCH:,} tokens/batch"
                + (", single-sequence long-prompt guard" if _use_single_sequence_mb else "")
                + (f", l2_cap={l2_cap:,}" if l2_cap > 0 else "")
            )

        output_tokens = []
        prefill_sequences = [
            ctx.pool.get_sequence(ctx.local_to_uuid[local_idx])
            for local_idx in batch
        ]
        prefill_debug = ctx._phase_prefill_debug
        _profile_debug_key = _prefill_profile_debug_key()
        _prefill_profile_enabled = (
            _debug_flag_enabled(prefill_debug.get(_profile_debug_key))
            if _profile_debug_key
            else False
        )
        _prefill_profile_logits = []
        # Model-declared prefill FP32 lm_head debug key: read once here so the
        # per-micro-batch lm_head epilogue below costs one local bool test.
        _lmhead_fp32_key = _prefill_lmhead_fp32_debug_key()
        _lmhead_fp32 = (
            _debug_flag_enabled(prefill_debug.get(_lmhead_fp32_key))
            if _lmhead_fp32_key
            else False
        )
        # Batch-level ``prefix_pool_epilogue_trace`` on the UNPOOLED path: the
        # same keys as the pooled wave, so one armed batch traces whichever
        # prefill runs (the first batch on a fresh server, or reuse OFF).
        # None in production: ``prefill_debug`` is read once above for
        # ``k3_prefill_profile``, and this one membership test on it is the
        # whole cost of the trace being off - no tracer, no import.
        unpooled_trace = None
        if _EPILOGUE_TRACE_DEBUG_FLAG in prefill_debug:
            from batchgen.prefix_reuse.epilogue_trace import tracer_from_debug
            from batchgen.prefix_reuse.probe_guard import run_probe

            unpooled_trace = run_probe(
                "epilogue_trace.setup",
                lambda: tracer_from_debug(
                    prefill_debug, rank=ctx.rank, path="unpooled"
                ),
                rank=ctx.rank,
            )
        if unpooled_trace is not None:
            logging.info(
                "[EPILOGUE_TRACE] rank=%s armed path=unpooled: sequences=%s "
                "micro_batches=%s probe_token=%s",
                ctx.rank, len(prefill_sequences), len(micro_batches),
                unpooled_trace.probe_token,
            )

        # Pure forward wall time: started here so configure_prefill (already
        # reported separately as `Config completed`) is NEVER folded in.
        _prefill_forward_t0 = time.perf_counter()
        with torch.inference_mode(), ctx._weight_passes.scope("prefill"):
            for batch_idx, (seq_start, seq_end) in tqdm(
                enumerate(micro_batches),
                total=len(micro_batches),
                desc="Prepacked Prefill",
                disable=(ctx.rank != 0)  # Only show progress on rank 0
            ):
                # Feed watchdog during long prefill operations
                feed_watchdog()
                ctx._weight_passes.begin(carry=batch_idx + 1 < len(micro_batches))

                # Get sequences for this micro-batch
                batch_seq_lengths = seq_lengths_list[seq_start:seq_end]
                batch_full_seq_lengths = full_seq_lengths[seq_start:seq_end]
                batch_compute_cached = compute_cached_tokens[seq_start:seq_end]
                batch_attached_tokens = attached_tokens[seq_start:seq_end]
                batch_lookup_results = prefix_lookup_results[seq_start:seq_end]
                batch_num_seqs = seq_end - seq_start

                # Extract tokens for this micro-batch
                batch_input_ids = []
                batch_position_ids = []
                token_offset = sum(seq_lengths_list[:seq_start])  # Offset into flat tensors

                for seq_idx in range(seq_start, seq_end):
                    seq_len = seq_lengths_list[seq_idx]
                    # Calculate where this sequence's tokens are in the flat tensor
                    seq_token_start = sum(seq_lengths_list[:seq_idx])
                    seq_token_end = seq_token_start + seq_len

                    batch_input_ids.append(packed_input_ids_flat[seq_token_start:seq_token_end])
                    batch_position_ids.append(packed_position_ids_flat[seq_token_start:seq_token_end])

                batch_input_ids_flat = torch.cat(batch_input_ids, dim=0)
                batch_position_ids_flat = torch.cat(batch_position_ids, dim=0)
                if (
                    hasattr(ctx.parallel_manager, "prefill_uses_resident_ep")
                    and ctx.parallel_manager.prefill_uses_resident_ep()
                ):
                    _sync_prefill_moe_rank_counts(
                        int(batch_input_ids_flat.numel()),
                        reason=f"prefill_microbatch_{batch_idx}",
                    )

                batch_local_indices = batch[seq_start:seq_end]
                local_to_global_seq_id_map = {}
                for local_idx in batch_local_indices:
                    uuid = ctx.local_to_uuid.get(local_idx)
                    if uuid is None:
                        raise RuntimeError(
                            f"Rank {ctx.rank}: missing UUID for prefill local_idx={local_idx}"
                        )
                    seq = ctx.pool.get_sequence(uuid)
                    if seq is None:
                        raise RuntimeError(
                            f"Rank {ctx.rank}: missing SequenceEntry for prefill uuid={uuid[:8]}"
                        )
                    local_to_global_seq_id_map[local_idx] = seq.global_idx

                batch_spans = build_prefill_sequence_spans(
                    batch_local_indices,
                    batch_seq_lengths,
                    ctx.local_to_uuid,
                    local_to_global_seq_id_map,
                )
                # Pinned source + non_blocking: a pageable H2D here blocks the
                # host until the copy lands, i.e. once per micro-batch.
                batch_cu_seqlens = torch.tensor(
                    prefill_sequence_spans_to_cu_seqlens(batch_spans),
                    dtype=torch.int32,
                ).pin_memory().to(ctx.torch_device, non_blocking=True)
                batch_max_seqlen = max(batch_seq_lengths)
                prefix_materialization = None
                if any(tokens > 0 for tokens in batch_compute_cached):
                    if any(result is None for result in batch_lookup_results):
                        raise RuntimeError(
                            "prefix-hit microbatch is missing lookup results"
                        )
                    from batchgen.prefix_reuse.materialization import (
                        materialize_gpt_oss_prefixes,
                    )

                    host_page_tokens = int(
                        ctx.prefix_runtime.group_specs[0]
                        .raw_page_tokens
                    )
                    # Sized by the same function the micro-batch planner
                    # capped against the prefill-phase prefix KV budget.
                    gpu_config = _prefix_materialization_kv_config(
                        batch_full_seq_lengths
                    )
                    temporary_manager = _new_prefill_temporary_gpu_kv_manager(gpu_config)
                    temporary_manager.initialize()
                    prefix_materialization = materialize_gpt_oss_prefixes(
                        gpu_manager=temporary_manager,
                        host_worker_view=(
                            ctx.core_engine.host_paged_kv_worker_view
                        ),
                        coordinator=ctx.prefix_coordinator,
                        lookup_results=batch_lookup_results,
                        sequence_ids=(
                            prefill_sequence_spans_to_global_seq_ids(batch_spans)
                        ),
                        prompt_lengths=batch_full_seq_lengths,
                        compute_cached_tokens=batch_compute_cached,
                        raw_page_tokens=host_page_tokens,
                        collect_metrics=ctx.prefix_cache_debug_stats,
                        host_page_bytes_all_layers=(
                            ctx.prefix_runtime
                            .host_page_bytes_all_layers
                        ),
                    )
                    ctx.prefix.begin_materialization(prefix_materialization)

                # Set up the attention wrappers for this micro-batch.
                # These class attrs are the per-step worker->model contract read
                # by attention wrappers; see semantics in
                #   batchgen-context/architecture/PSM_WORKER_CONTRACT.md (§2)
                _install_prefill_prepack_metadata(
                    batch_cu_seqlens,
                    batch_max_seqlen,
                    batch_num_seqs,
                    batch_seq_lengths,
                    batch_position_ids_flat,
                    batch_spans,
                    prefix_materialization,
                    batch_full_seq_lengths,
                    batch_compute_cached,
                    batch_attached_tokens,
                )

                # DEBUG (env-gated): per-layer HBM watermarks. Cheap (allocator
                # bookkeeping is CPU-side, no sync) and independent of the
                # allocator-history trace, so it still localises the peak layer
                # if the trace ring buffer wraps.
                _memprof_layers = os.environ.get("BATCHGEN_MEM_PROFILE", "0") == "1"
                # The allocator-history ring buffer only holds the LAST max_entries
                # events, and one K3 prefill emits ~2e7 of them (896-expert
                # moe_infer loop x 92 layers), so a whole-forward trace only ever
                # retains the tail. The HBM peak is set in the FIRST layer, so
                # BATCHGEN_MEM_PROFILE_STOP_LAYER=N dumps and stops recording right
                # after layer N: a short, wrap-free trace of the window that
                # actually contains the peak.
                _memprof_stop_layer = int(os.environ.get("BATCHGEN_MEM_PROFILE_STOP_LAYER", "-1"))
                _memprof_probe = None
                if _memprof_layers:
                    def _memprof_probe(layer_idx, decoder_layer, block_residual,
                                       _stop_layer=_memprof_stop_layer):
                        logging.info(
                            f"[MEMPROF-L] rank={ctx.rank} layer={layer_idx} "
                            f"attn={type(getattr(decoder_layer, 'self_attn', decoder_layer)).__name__} "
                            f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GiB "
                            f"cum_peak={torch.cuda.max_memory_allocated()/2**30:.3f}GiB "
                            f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GiB "
                            f"bres={tuple(block_residual.shape) if block_residual is not None else None}"
                        )
                        if layer_idx == _stop_layer:
                            _p = os.path.join(
                                os.environ.get("BATCHGEN_MEM_PROFILE_DIR", "/tmp"),
                                f"memprof_rank{ctx.rank}_thru_layer{layer_idx}_{int(time.time())}.pickle",
                            )
                            torch.cuda.memory._dump_snapshot(_p)
                            torch.cuda.memory._record_memory_history(enabled=None)
                            logging.info(
                                f"[MEMPROF] Rank {ctx.rank}: stop-layer snapshot -> {_p} "
                                f"(peak_alloc so far={torch.cuda.max_memory_allocated()/2**30:.3f}GiB)"
                            )

                # Last-token row of each sequence in this micro-batch.
                last_token_indices = batch_cu_seqlens[1:] - 1
                if unpooled_trace is not None:
                    # Opens the chunk's gather-side record; the record itself
                    # is written inside the model pass (from the real gather,
                    # or by the asserted unsharded helper).
                    unpooled_trace.begin_chunk(batch_idx)
                # The ONE model loop (embed -> layers -> depth-mix -> norm ->
                # tail gather -> lm_head), shared with the pooled driver.
                # D7.5 converted the pass and left this call transitional: a
                # still-worker-shaped driver had to build the pass's context
                # itself and keep the direct engine call, because routing it
                # through the worker's delegator would have made the engine
                # file name a worker attribute (`_prefill_model_pass`) it had
                # never named. D7.6 converted this driver, so the pass is a
                # collaborator like the rest and its context is the
                # delegator's to build -- which is also where the
                # unsharded-gather recorder is resolved, so this body no
                # longer names it either.
                logits = _prefill_model_pass(
                    batch_input_ids_flat.to(ctx.torch_device, dtype=torch.int64),
                    last_token_indices,
                    lmhead_fp32=_lmhead_fp32,
                    trace=unpooled_trace,
                    layer_probe=_memprof_probe,
                )
                if _prefill_profile_enabled:
                    _prefill_profile_logits.append(logits.detach())

                batch_sequences = [
                    ctx.pool.get_sequence(ctx.local_to_uuid[local_idx])
                    for local_idx in batch_local_indices
                ]
                batch_new_tokens = _select_tokens(logits, batch_sequences)
                if batch_new_tokens.shape[0] != batch_num_seqs:
                    raise RuntimeError(
                        f"Rank {ctx.rank}: prefill token selection shape mismatch, "
                        f"got {batch_new_tokens.shape[0]} rows for {batch_num_seqs} sequences"
                    )
                if unpooled_trace is not None:
                    # One line per sequence, from the SAME logits the token
                    # choice consumed. The gather-side facts were recorded by
                    # the gather itself (or, where no gather exists, by the
                    # asserted single-rank helper), so nothing is hand-written
                    # here: the chunk was opened before the gather so those
                    # records survive to this line.
                    unpooled_trace.emit(
                        table_rows=list(range(batch_num_seqs)),
                        tail_rows=last_token_indices.tolist(),
                        wave_indices=list(range(batch_num_seqs)),
                        global_ids=[int(seq.global_idx) for seq in batch_sequences],
                        uuids=[str(seq.uuid) for seq in batch_sequences],
                        tokens=[int(token) for token in batch_new_tokens],
                        logits=logits,
                    )
                output_tokens.append(batch_new_tokens)
                ctx._weight_passes.end()

                if prefix_materialization is not None:
                    _retire_prefill_pending_offloads(
                        device=ctx.torch_device,
                        reason="before releasing prefix materialization",
                    )
                    _close_prefix_materialization(
                        prefix_materialization,
                        empty_cuda_cache=True,
                    )
                    ctx.prefix.end_materialization(prefix_materialization)
                    _clear_prefill_prefix_materialization()


        # Keep the historical host-enqueue boundary for backwards-compatible
        # diagnostics, then establish two stronger completion boundaries. A host
        # perf-counter sample alone does not prove that a non-default CUDA stream
        # has finished, and the last layer's KV D2H task is intentionally not on
        # the compute stream.
        _prefill_forward_host_s = time.perf_counter() - _prefill_forward_t0
        torch.cuda.current_stream(ctx.torch_device).synchronize()
        _prefill_forward_gpu_complete_s = time.perf_counter() - _prefill_forward_t0
        # The FIRST generated tokens, straight out of prefill: a cross-check
        # of the response path (max_tokens=1 requests complete right after
        # prefill). Read once per wave after the completion boundary above,
        # never per micro-batch, so it adds no host-device sync. Rank 0 only;
        # ids only (the worker has no tokenizer -- decode them client-side).
        if ctx.rank == 0 and output_tokens:
            _ids = torch.cat([t.reshape(-1) for t in output_tokens]).tolist()
            logging.info(
                "[PREFILL] first sampled token ids: %s ... last: %s (n=%d)",
                _ids[:16], _ids[-8:], len(_ids))
        _num_final_kv_tasks = _retire_prefill_pending_offloads(
            device=ctx.torch_device,
            reason="prefill metrics KV-ready boundary",
        )
        _prefill_kv_ready_s = time.perf_counter() - _prefill_forward_t0
        if _prefill_profile_enabled:
            _prefill_profile_topk = []
            for profile_logits in _prefill_profile_logits:
                top_values, top_indices = torch.topk(
                    profile_logits,
                    k=min(8, profile_logits.shape[-1]),
                    dim=-1,
                )
                _prefill_profile_topk.append({
                    "ids": top_indices.cpu().tolist(),
                    "values": top_values.cpu().tolist(),
                })
            _emit_prefill_profile_log(_prefill_profile_topk)

        # Structured prefill record, one JSON line per rank that actually ran a
        # prefill (batchgen-benchmark docs/prefill_metrics_proposal.md). The
        # report tool prefers this over scraping the tqdm bar, which is
        # presentation, not an API.
        #
        # Deliberately NOT gated on rank 0, departing from the proposal's
        # "rank 0 only". prefill_prepacked runs only under
        # `if local_prefill_indices:`, and the tqdm bar above is
        # disable=(self.rank != 0) -- so when rank 0 owns none of the batch
        # there is neither a bar nor a rank-0 line anywhere in the log, and the
        # run reports `Prefill: 0.0s` with nothing to scrape. That is exactly
        # what the 131,069-token run produced when rank 2 owned the sequence.
        # Every participating rank emits its own tagged line; the wall time for
        # the batch is the MAX of each timing field over the emitting ranks.
        # `prefill_s` retains its historical host-forward meaning; schema-aware
        # reporters use `prefill_kv_ready_s` as the canonical capability boundary.
        # The legacy/full-attention path does not build a WavePrefixPlan, but it
        # still has the same workload geometry. Keep the stress metric contract
        # comparable: every prompt is recomputed, one item row is emitted per
        # sequence, and each FA3 micro-batch is one chunk. Causal pairs are the
        # exact full-attention work count for each prompt.
        legacy_full_attention_pairs = sum(
            (int(seq_len) * (int(seq_len) + 1)) // 2
            for seq_len in seq_lengths_list
        )
        logging.info("[METRICS] %s", json.dumps({
            "component": "prefill_full_attention",
            "phase": "prefill",
            "prefill_metrics_contract": "forward-host+gpu-complete+kv-ready-v1",
            "prefill_s": _prefill_forward_host_s,
            "prefill_forward_host_s": _prefill_forward_host_s,
            "prefill_forward_gpu_complete_s": _prefill_forward_gpu_complete_s,
            "prefill_kv_ready_s": _prefill_kv_ready_s,
            "final_kv_offload_tasks_retired": _num_final_kv_tasks,
            "sequences": num_sequences,
            "prompt_tokens": total_tokens_all,
            "computed_tokens": total_tokens_all,
            "full_attention_pairs": legacy_full_attention_pairs,
            "item_rows": num_sequences,
            "chunks": len(micro_batches),
            "saved_tokens": 0,
            "recomputed_tokens": total_tokens_all,
            "tokens_total": total_tokens_all,
            "seq_len_min": min(seq_lengths_list) if seq_lengths_list else 0,
            "seq_len_max": max(seq_lengths_list) if seq_lengths_list else 0,
            "micro_batches": len(micro_batches),
            "max_tokens_per_micro_batch": MAX_TOKENS_PER_MICRO_BATCH,
            "world_size": ctx.world_size,
            "rank": ctx.rank,
            # Guarded: the proposal's unguarded output_tokens[0] is an IndexError
            # on a rank that ran zero micro-batches.
            "first_sampled_token_ids": (
                output_tokens[0].reshape(-1).tolist()[:16] if output_tokens else []
            ),
        }, separators=(",", ":")))

        # Reset prepack mode
        _reset_prefill_prepack_metadata()

        # Log timing summary for GPT-OSS if timing was enabled
        _log_prefill_timing()

        new_tokens = torch.cat(output_tokens, dim=0)
        return _write_prefill_tokens(batch, new_tokens)

    def _prefill_prepacked_pool(
        self, ctx: PrefillPoolWaveRunContext, batch: list[int], *,
        _construct_prefill_pool: Callable[[object], None],
        _new_pool_epilogue_tracer: Callable[[object], object],
        _bind_prefill_pool_segments: Callable[[object], None],
        _bind_prefill_pool_layer_state: Callable[[object, object], None],
        _materialized_segment_loader: Callable[[object], object],
        feed_watchdog: Callable[[], None],
        _install_prefill_pool_rows: Callable[..., None],
        _load_materialized_segments: Callable[..., int],
        _prefill_model_pass: Callable[..., object],
        _select_tokens: Callable[..., torch.Tensor],
        _release_recurrent_state_slots: Callable[[list], None],
        _drop_prefill_pool_offload_recorder: Callable[[], None],
        _unbind_prefill_pool_segments: Callable[[], None],
        _write_prefill_tokens: Callable[..., torch.Tensor],
        _sync_prefill_moe_rank_counts: Optional[Callable[..., object]] = None,
    ) -> torch.Tensor:
        """Prefill a planned wave: each pooled segment once, then every tail.

        Converted in D7.5. :class:`PrefillPoolWaveRunContext` carries the three
        rank identities, the workspace bound, the sequence pool and its map,
        the PSM, the weight-copy pipeline, the planned wave and the memory
        baseline; the fourteen worker methods this body called arrive as
        keyword-only collaborators. Fourteen, not thirteen: the shared model
        pass is now converted too, so it no longer accepts the worker and is
        reached as a collaborator like the rest -- the still-worker-shaped
        prepacked driver (D7.6) keeps the direct engine call and builds the
        pass's context at its own call site, so this file names no worker
        attribute it did not name before.

        The four stores in the ``finally`` (``wave.pool.kernel_dump`` and the
        three row handles) are in-place mutations of the pool the wave carries,
        not worker attributes, so the stage declares no outcome. Both
        ``tolist()`` reads keep their place: the trace row list inside the
        armed-tracer branch of a tail chunk, and the metrics line's sampled ids
        after the wave has drained.
        """
        from batchgen.prefix_reuse.wave_plan import prefill_plan_work

        wave = ctx._prefill_pool_wave
        pool_base = ctx._prefill_pool_base
        if wave.pool is None:
            constructed_base = _construct_prefill_pool(wave)
            if constructed_base is not None:
                pool_base = constructed_base
        index_of = {uuid: index for index, uuid in enumerate(wave.uuids)}
        order = [index_of[ctx.local_to_uuid[local_idx]] for local_idx in batch]
        if sorted(order) != list(range(len(wave.uuids))):
            raise RuntimeError(
                f"Rank {ctx.rank}: prefill batch does not match the planned wave"
            )
        workspace = int(
            ctx.engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        )
        # The model seams prefill_prepacked also goes through (K3 block
        # residual + depth mix, streamed-SP8 row-shard gather, vocab-parallel
        # lm_head) live in the shared ``_prefill_model_pass``, duck-typed so
        # they collapse to the plain path.
        # Batch-level ``prefix_pool_epilogue_trace``: None in production.
        epilogue_trace = _new_pool_epilogue_tracer(wave)
        if epilogue_trace is not None:
            # The wave boundary is the earliest point this seam can stamp: the
            # plan and the Host attachment happen in the reservation
            # transaction, before this method is entered.
            epilogue_trace.phase(
                "wave_begin",
                # Rows, so loaded segments do not count: they run none.
                rows=len(wave.computed_segments()) + len(wave.global_ids),
                tokens=wave.plan.computed_tokens,
                chunks=len(wave.plan.chunks),
            )
        tokens_by_index = {}
        executed = 0
        workspace_peak = 0
        reserved_peak = 0
        base_alloc, base_reserved, base_other = pool_base
        # As in prefill_prepacked: layers offload through these views, and a DSA
        # model writes its indexer keys through the aux one.
        _bind_prefill_pool_segments(wave)
        # The pool row of an engine layer comes from the model's own pool
        # layout, never from a KV cache's layer mapping: a cache that keeps
        # every layer resolves to itself and would index past the pool.
        pool_layout = getattr(ctx.parallel_manager, "prefill_pool_layout", None)
        _bind_prefill_pool_layer_state(wave, pool_layout)
        # Staging for the wave's loads; None unless it materializes something.
        materialized_loader = _materialized_segment_loader(wave)
        materialized_tokens = 0
        offload_recorder_handed_off = False
        try:
            start = time.perf_counter()
            for chunk_index, chunk in enumerate(
                tqdm(wave.plan.chunks, desc="Pool Prefill", disable=(ctx.rank != 0))
            ):
                feed_watchdog()
                ctx._weight_passes.begin(
                    carry=chunk_index + 1 < len(wave.plan.chunks)
                )
                rows = wave.executor.build(chunk)
                if epilogue_trace is not None:
                    epilogue_trace.chunk_begin(
                        epilogue_trace.chunk + 1,
                        rows=len(rows.items),
                        tokens=int(rows.input_ids.numel()),
                    )
                host_ids, host_starts = wave.row_host_targets(rows)
                _install_prefill_pool_rows(rows, host_ids, host_starts)
                # Before the forward, never during it: every layer's pool row
                # holds the committed prefix by the time any row attends over
                # it, and a failure here has not yet touched the forward.
                materialized_tokens += _load_materialized_segments(
                    wave, rows, materialized_loader
                )
                if (
                    hasattr(ctx.parallel_manager, "prefill_uses_resident_ep")
                    and ctx.parallel_manager.prefill_uses_resident_ep()
                ):
                    if _sync_prefill_moe_rank_counts is None:
                        raise RuntimeError(
                            f"Rank {ctx.rank}: resident-EP pool prefill requires "
                            "_sync_prefill_moe_rank_counts collaborator"
                        )
                    _sync_prefill_moe_rank_counts(
                        int(rows.input_ids.numel()),
                        reason=f"prefill_pool_chunk_{chunk_index}",
                    )
                # The ONE model loop (embed -> layers -> depth-mix -> norm ->
                # tail gather -> lm_head), shared with the prepacked driver.
                # A chunk with no tail rows computes pooled segments only:
                # the pass runs every layer (the KV offloads are the product)
                # and returns None. The pooled wave has never read the
                # unpooled driver's lm_head FP32 debug key; this step is
                # behaviour-preserving, so it keeps passing False.
                # The pass is now converted too, so it arrives as a
                # collaborator instead of being called on the engine with the
                # worker: its context is the delegator's to build.
                logits = _prefill_model_pass(
                    rows.input_ids,
                    rows.tail_rows if rows.tail_wave_indices else None,
                    lmhead_fp32=False,
                    trace=epilogue_trace,
                )
                if rows.tail_wave_indices:
                    selected = _select_tokens(
                        logits,
                        [ctx.pool.get_sequence(wave.uuids[i]) for i in rows.tail_wave_indices],
                    )
                    for row, index in enumerate(rows.tail_wave_indices):
                        tokens_by_index[index] = selected[row]
                    if epilogue_trace is not None:
                        # The pairing side of the trace: the row -> wave index
                        # -> uuid -> global id chain, beside the gather-side
                        # facts the recorder already holds.
                        epilogue_trace.emit(
                            table_rows=[
                                row for row, item in enumerate(rows.items)
                                if item.kind == "tail"
                            ],
                            tail_rows=rows.tail_rows.tolist(),
                            wave_indices=list(rows.tail_wave_indices),
                            global_ids=list(wave.global_ids),
                            uuids=list(wave.uuids),
                            tokens=[int(token) for token in selected],
                            # The SAME tensor _select_tokens consumed: full
                            # vocabulary in both branches (the vocab-parallel
                            # head all-gathers before returning).
                            logits=logits,
                        )
                # The chunk's hidden state and the K3 block-residual buffer
                # were dropped/released inside the model pass before it
                # returned (PREFILL_MEMORY_AUDIT.md fix 3).
                ctx._weight_passes.end()
                executed += int(rows.input_ids.numel())
                wave.executor.finish(chunk)
                if epilogue_trace is not None:
                    epilogue_trace.chunk_end(
                        rows=len(rows.items),
                        tokens=int(rows.input_ids.numel()),
                    )
                # Allocated bytes are what a chunk needs. The allocator's reserve
                # grows into whatever the pool left free and drops cached blocks
                # only when a cudaMalloc fails, so it is reported, not checked.
                free_now, device_total = torch.cuda.mem_get_info(ctx.local_rank)
                reserved_now = torch.cuda.memory_reserved(ctx.local_rank)
                reserved_peak = max(
                    reserved_peak,
                    torch.cuda.max_memory_reserved(ctx.local_rank) - base_reserved
                    + (device_total - free_now - reserved_now) - base_other,
                )
                peak = torch.cuda.max_memory_allocated(ctx.local_rank) - base_alloc
                workspace_peak = max(workspace_peak, peak)
                if peak > workspace:
                    raise RuntimeError(
                        f"Rank {ctx.rank}: prefill workspace peaked at {peak} B, above the "
                        f"{workspace} B kept beside the prefix pool"
                    )
            prefill_s = time.perf_counter() - start
            if epilogue_trace is not None:
                # The last stamp a rank emits before it leaves the pooled
                # prefill: comparing wave_end across the two nodes is what
                # shows whether one group entered decode while the other was
                # still inside a pooled chunk.
                epilogue_trace.phase(
                    "wave_end",
                    elapsed_ms=prefill_s * 1e3,
                    tokens=executed,
                    chunks=len(wave.plan.chunks),
                )
            if executed != wave.plan.computed_tokens:
                raise RuntimeError(
                    f"Rank {ctx.rank}: pool prefill ran {executed} tokens, planned "
                    f"{wave.plan.computed_tokens}"
                )
            wave.executor.close()
            # The wave reached its end, so the offload recorder is handed to
            # _verify_prefill_pool_offload_bytes - which runs after the D2H has
            # retired, outside this method - and only it may clear the recorder.
            offload_recorder_handed_off = True
        finally:
            if wave.pool.free_pages != wave.pool.num_pages:
                logging.error("[PREFIX_POOL] Rank %s: pool released with pages still held", ctx.rank)
            # A segment's recurrent state is keyed by its pseudo sequence id and
            # has to live across the chunks that continue it, so it is released
            # here — the wave is over and no later batch carries those ids.
            _release_recurrent_state_slots(list(wave.segment_sids.values()))
            if materialized_loader is not None:
                for group_loader in materialized_loader.values():
                    group_loader.release()
            # Probe recorder teardown, unconditional: a wave that died anywhere
            # above must not leave its records attached to a class attribute or
            # to a pool the next wave inherits. The dump recorder is finished
            # either way - it writes per chunk, nothing consumes it later - and
            # the offload recorder is dropped UNLESS this wave completed and
            # handed it to the post-D2H verification step.
            wave.pool.kernel_dump = None
            if not offload_recorder_handed_off:
                _drop_prefill_pool_offload_recorder()
            wave.pool.k = wave.pool.v = wave.pool.indexer = None
            _unbind_prefill_pool_segments()
            torch.cuda.empty_cache()
        work = prefill_plan_work(wave.plan)
        new_tokens = torch.stack([tokens_by_index[index] for index in order])
        # Ledger-contract fields the prepacked path already carries
        # (prefill_metrics_proposal.md): without seq_len_* a single-S run
        # cannot bind its FLOPs model, and without the sampled ids a pooled
        # wave has no determinism witness, so pooled waves were falling out
        # of prefill_report entirely. The wave is complete and the barrier
        # above has drained the compute stream, so the tolist() is a
        # wave-boundary scalar transfer, same as the prepacked emission.
        wave_seq_lens = [
            int(ctx.pool.get_sequence(uuid).prompt_length)
            for uuid in wave.uuids
        ]
        logging.info("[METRICS] " + json.dumps({
            "component": "prefix_pool",
            "phase": "prefill",
            "rank": ctx.rank,
            "sequences": len(order),
            "prompt_tokens": wave.plan.prompt_tokens,
            "computed_tokens": executed,
            "full_attention_pairs": work.full_attention_pairs,
            "item_rows": work.item_rows,
            "saved_tokens": wave.plan.prompt_tokens - executed,
            "materialized_tokens": materialized_tokens,
            "materialized_segments": len(wave.materialized),
            "segments": len(wave.plan.segments),
            "chunks": len(wave.plan.chunks),
            "threshold": wave.plan.threshold,
            "pool_pages": wave.pool.num_pages,
            "peak_pool_pages": wave.plan.peak_pool_pages,
            "workspace_peak_bytes": workspace_peak,
            "reserved_peak_bytes": reserved_peak,
            "prefill_s": prefill_s,
            "seq_len_min": min(wave_seq_lens) if wave_seq_lens else 0,
            "seq_len_max": max(wave_seq_lens) if wave_seq_lens else 0,
            "world_size": ctx.world_size,
            "first_sampled_token_ids": (
                new_tokens.reshape(-1).tolist()[:16]
            ),
        }, separators=(",", ":")))
        return _write_prefill_tokens(batch, new_tokens)

    def _write_prefill_tokens(
        self, ctx: PrefillTokenWritebackContext, batch: list[int],
        new_tokens: torch.Tensor, *,
        _append_trajectory_token: Callable[..., None],
        _should_stop_at_eos: Callable[..., bool],
    ) -> torch.Tensor:
        """Store each sequence's first generated token (batch order).

        Converted in D7.5. Both prefill drivers end here, so this reads its
        own three values (:class:`PrefillTokenWritebackContext`) rather than
        sharing either driver's wider context. The EOS latch it sets lives on
        the sequence the pool handed back, in place, so no outcome is needed.
        The device copy stays where it was -- ONE ``new_tokens.cpu()`` before
        the loop, and both per-row ``.item()`` reads inside it, on the host
        copy.
        """
        if new_tokens.shape[0] != len(batch):
            raise RuntimeError(
                f"Rank {ctx.rank}: prefill writeback shape mismatch, "
                f"got {new_tokens.shape[0]} rows for {len(batch)} local sequences"
            )

        # Update sequence state after prefill
        # For evicted re-entry: first new token goes at decoded_length offset (not 0)
        new_tokens_cpu = new_tokens.cpu()
        for i, local_idx in enumerate(batch):
            uuid = ctx.local_to_uuid[local_idx]
            seq = ctx.pool.get_sequence(uuid)
            _append_trajectory_token(seq, int(new_tokens_cpu[i].item()))
            # The unified book owns the append position. Keep the scalar
            # completion counter in lockstep for fresh prefill and KV re-entry.
            seq.advance_one_token()

            # Check for EOS respecting ignore_eos flag
            if _should_stop_at_eos(new_tokens_cpu[i].item(), seq):
                seq.eos_reached = True

        return new_tokens

    def _prepare_prefill_batch(
        self, *,
        core_engine,
        enable_host_kv_eviction,
        enable_prefix_cache,
        global_batch,
        local_rank,
        prefix_cache_coordinator,
        prefix_cache_debug_stats,
        prefix_cache_runtime_config,
        rank,
        rank_ctx,
        torch_device,
        world_size,
        prefill_wave_ordinal: int,
        prefill_binding_cap_counts: Dict[str, int],
        assign_decode_dp_groups,
        check_decode_dp_group_plan_identical,
        describe_prefill_admission_blockers,
        emit_prefix_cache_metric,
        get_effective_chunk_size,
        get_host_kv_free_pages,
        get_host_kv_total_pages,
        get_num_nodes,
        host_views_by_group,
        make_prefill_selection_request,
        prefill_candidate_digest,
        prefill_prefix_pool_enabled,
        prefill_prefix_pressure,
        prefill_sequence_limits,
        prefix_host_resource_fields,
        reject_unsatisfiable_prefill_requests,
        trajectory_frontier_eviction_hook,
        trajectory_tokens,
    ) -> Tuple[List[str], PrepareOutcome]:
        """
        Select sequences for prefill based on HOST KV cache capacity.

        Key constraint: Host KV cache is PER NODE.
        - Each node has its own host KV capacity
        - Sequences assigned to ranks on node N use node N's host KV
        - Must check per-node capacity, not global

        With dynamic host KV reservation, sequences only need prompt + chunk_size
        pages initially (not the full kv_token_budget). This allows more sequences
        to be prefilled concurrently.

        EVICTED sequences get weighted priority (more decoded = higher priority)
        and re-enter through the prefill path.
        """
        # State values and bound operations arrive as explicit inputs.
        wave_ordinal = prefill_wave_ordinal
        # Collect candidates: evicted sequences first (weighted priority), then new
        evicted_uuids = []
        if enable_host_kv_eviction:
            evicted_uuids = global_batch.get_sequences_by_status(SequenceStatus.EVICTED)
            # Weighted priority: more decoded tokens = higher priority (less wasted work)
            evicted_uuids.sort(key=lambda u: (
                -global_batch.get_sequence(u).total_decoded_before_eviction,
                global_batch.get_sequence(u).global_idx
            ))

        queueing_uuids = global_batch.get_sequences_by_status(SequenceStatus.QUEUEING)
        queueing_uuids.sort(key=lambda uuid: global_batch.get_sequence(uuid).global_idx)

        all_candidates = evicted_uuids + queueing_uuids
        admission_state = None
        admission_selection = None
        prepared_admission_totals = None
        admission_live = False
        # Reset here, not at the reservation: _prepare_prefill_batch always runs
        # before _reserve_prefill_host_kv in the scheduler loop, so an iteration
        # that selects nothing reports "not attempted" rather than carrying the
        # previous iteration's verdict into the guard.
        reservation_outcome = None
        if not all_candidates:
            # Clause C7: nothing offered -- the scheduling pool gave this wave
            # no QUEUEING or EVICTED candidate. Recorded so an idle formation
            # is distinguishable from a capacity-bound one in the summary.
            wave_ordinal = record_prefill_binding_cap(
                wave_ordinal=wave_ordinal,
                binding_cap_counts=prefill_binding_cap_counts,
                rank=rank,
                record=PrefillWaveCapRecord(
                    cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
                    candidates_offered=0,
                    candidates_admitted=0,
                    admitted_prompt_tokens=0,
                ),
            )
            return [], PrepareOutcome(
                admission_state=admission_state,
                admission_selection=admission_selection,
                admission_totals=prepared_admission_totals,
                admission_live=admission_live,
                reservation_outcome=reservation_outcome,
                wave_ordinal=wave_ordinal,
            )

        num_nodes = get_num_nodes()
        chunk_size = get_effective_chunk_size()
        sequence_limits = prefill_sequence_limits()
        node_sequence_free = sequence_limits.get("max_sequences_per_node")
        rank_sequence_free = sequence_limits.get("max_sequences_per_rank")
        if node_sequence_free is not None and rank_sequence_free is not None:
            raise ValueError(
                "prefill sequence capacity must be scoped to rank or node, not both"
            )
        if node_sequence_free is not None:
            limit_scope = 2
            local_sequence_free = int(node_sequence_free)
        elif rank_sequence_free is not None:
            limit_scope = 1
            local_sequence_free = int(rank_sequence_free)
        else:
            limit_scope = 0
            local_sequence_free = -1

        # Step 1: Get this node's host KV free pages
        local_host_free = get_host_kv_free_pages()

        # This iteration's live set, reported into the gather below so the
        # reclaim branch and the scheduler loop's no-progress guard both decide
        # on the OR across ranks. Read here because nothing between this point
        # and the guard changes a sequence status -- selection, admission
        # reclaim and the Host reservation do not -- while a rank-LOCAL read
        # lets ranks raise on different iterations, i.e. diverge on the very
        # failure path the guard exists to make clean.
        local_live = (
            global_batch.has_prefilled()
            or global_batch.has_in_decode()
            or global_batch.has_on_hold()
        )
        # Admission reclaim and the guard both branch on the candidate snapshot
        # each rank builds from its own global_batch. Carry a digest of the
        # fields that snapshot is derived from, so a divergence is named here
        # instead of sending one rank into a reclaim collective the others
        # never enter (same pattern as _check_pool_plan_identical).
        candidate_digest = prefill_candidate_digest(all_candidates)
        # Prefix-cache pressure moves while a prefix load or an attachment
        # release is in flight -- an attachment release in particular makes
        # pages reclaimable WITHOUT changing the free count -- which is what
        # separates "waiting on something" from "stuck" for the guard. Reading
        # it scans the coordinator's whole shared node table under its lock
        # (max_nodes tracks pool pages), so it is taken only when this node has
        # nothing live, the sole case where the guard can fire: a busy worker
        # pays nothing. Node-leader only, like the pool stats, and every rank of
        # the node uses the leader's gathered value, so gating on the leader's
        # own live set keeps the component rank-uniform.
        prefix_pressure = (
            prefill_prefix_pressure()
            if local_rank == 0 and not local_live
            else (-1, -1, -1)
        )
        # Retained prefix pages this node can reclaim right now (resident, no
        # attachment, no pending load). They join the admission budget below: a
        # retained prefix either gets attached at config time, dropping the
        # wave's demand and the evictable supply by the same page count, or
        # stays evictable for the reserve-time reclaim to release. Either way
        # demand <= free + reclaimable holds, so full-charge stays. Node-leader
        # only (one shared region per node); one O(max_nodes) scan under the
        # coordinator lock, same order as the pressure scan above, and unlike it
        # taken on every iteration -- which is why it mutates nothing.
        report_releasable = (
            prefix_cache_coordinator.count_releasable_pages(0)
            if (
                local_rank == 0
                and enable_prefix_cache
                and prefix_cache_coordinator is not None
            )
            else -1
        )

        # Step 2: Gather host KV plus persistent sequence capacity. Host KV is
        # one shared region per node, so only the node leader reports it --
        # free AND total pages, because the total is what makes "this request
        # can never fit the pool" decidable identically on every rank. KDA
        # state is per GPU; every rank reports its free count and the scheduler
        # uses the node minimum. This keeps every rank's selection identical
        # even if a prior lifecycle bug left one TP group asymmetric.
        report_node = rank_ctx.node_of(rank)
        report_host_free = local_host_free if local_rank == 0 else -1
        report_host_total = (
            get_host_kv_total_pages() if local_rank == 0 else -1
        )
        # One row per rank; -1 marks "not reported by this rank":
        #   [0] node id of this rank
        #   [1] Host KV free pages (node leader only)
        #   [2] sequence-slot limit scope: 0 none, 1 per rank, 2 per node
        #   [3] free sequence slots in that scope (-1 when unlimited)
        #   [4] Host KV total pages (node leader only): decides "can never
        #       fit" for the per-request rejection and the stall verdict
        #   [5] live bit: this rank has a prefilled/decoding/on-hold sequence;
        #       OR-reduced for the reclaim stall check and the progress guard
        #   [6] candidate digest (_prefill_candidate_digest); must be equal on
        #       every rank or PrefillAdmissionStateDivergence is raised
        #   [7..9] prefix-cache pressure of the node (resident nodes, active
        #       attachments, pending loads; node leader with nothing live
        #       only), so the guard tells an in-flight wait from a stall
        #   [10] reclaimable retained prefix pages of the node (node leader
        #       with the prefix cache only): joins the host admission budget
        free_tensor = torch.tensor(
            [
                report_node, report_host_free, limit_scope, local_sequence_free,
                report_host_total, int(local_live), candidate_digest,
                prefix_pressure[0], prefix_pressure[1], prefix_pressure[2],
                report_releasable,
            ],
            dtype=torch.int64,
            device=torch_device,
        )
        gathered = [torch.zeros_like(free_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, free_tensor)

        gathered_digests = {int(item[6].item()) for item in gathered}
        if len(gathered_digests) != 1:
            raise PrefillAdmissionStateDivergence(
                f"prefill admission candidates diverged across ranks: rank "
                f"{rank} digest {candidate_digest} over "
                f"{len(all_candidates)} candidates; gathered "
                f"{sorted(gathered_digests)}"
            )
        # Rank-uniform liveness. OR, not AND: a false "live" only postpones the
        # guard, a false "not live" fails a worker that still had work to do.
        admission_live = any(
            int(item[5].item()) != 0 for item in gathered
        )

        # Extract per-node host KV free/total pages and prefix pressure
        reports_by_node = {}
        totals_by_node = {}
        pressure_by_node = {}
        reclaimable_by_node = {}
        for item in gathered:
            node_id = int(item[0].item())
            host_free = int(item[1].item())
            if node_id >= 0 and host_free >= 0:
                reports_by_node[node_id] = host_free
                totals_by_node[node_id] = int(item[4].item())
                pressure_by_node[node_id] = (
                    int(item[7].item()), int(item[8].item()), int(item[9].item())
                )
                # -1 is "this leader runs no prefix cache", i.e. no reclaimable
                # supply -- never a negative budget contribution.
                reclaimable_by_node[node_id] = max(0, int(item[10].item()))
        per_node_host_free = []
        per_node_host_total = []
        per_node_prefix_pressure = []
        per_node_host_reclaimable = []
        for node in range(num_nodes):
            per_node_host_free.append(reports_by_node.get(node, 0))
            per_node_host_reclaimable.append(reclaimable_by_node.get(node, 0))
            # -1 means "no leader report": an unknown total must not be read as
            # a zero-page pool that can never fit anything.
            per_node_host_total.append(totals_by_node.get(node, -1))
            per_node_prefix_pressure.append(
                pressure_by_node.get(node, (-1, -1, -1))
            )
        # Pool sizes for the stall report. Gathered, so a multi-node stall can
        # name "can never fit" too, where the old rank-local read could not.
        # The stall raises below hand this local to the describing method
        # directly; the attribute write is the published snapshot the
        # scheduler loop's no-progress guard describes a LATER iteration from.
        admission_totals = tuple(per_node_host_total)
        prepared_admission_totals = admission_totals

        gathered_scopes = {int(item[2].item()) for item in gathered}
        if len(gathered_scopes) != 1:
            raise RuntimeError(
                f"prefill sequence-capacity scope diverged across ranks: "
                f"{sorted(gathered_scopes)}"
            )
        per_rank_sequence_free = None
        per_node_sequence_free = None
        gathered_scope = next(iter(gathered_scopes))
        if gathered_scope == 1:
            per_rank_sequence_free = [int(item[3].item()) for item in gathered]
        elif gathered_scope == 2:
            per_node_sequence_free = []
            for node in range(num_nodes):
                values = [
                    int(item[3].item())
                    for item in gathered
                    if int(item[0].item()) == node
                ]
                if not values:
                    raise RuntimeError(
                        f"missing persistent sequence-capacity report for node {node}"
                    )
                per_node_sequence_free.append(min(values))
        elif gathered_scope != 0:
            raise RuntimeError(
                f"unknown prefill sequence-capacity scope {gathered_scope}"
            )

        if rank == 0:
            logging.info(f"Per-node host KV free pages: {per_node_host_free} (chunk_size={chunk_size})")
            if per_node_sequence_free is not None:
                logging.info(
                    f"[PREFILL] Persistent sequence slots free by node: "
                    f"{per_node_sequence_free}"
                )

        # Under G>1 the selection request maps each candidate to a node via its
        # decode_dp_group, so every candidate must already carry one. Newly
        # queued sequences are grouped later (at the decode transition), so a
        # wave mixing queued with evicted candidates would raise "sequence ...
        # has no decode_dp_group before TP prefill selection". Stamp them here:
        # _assign_decode_dp_groups is documented to run at admission/prefill
        # config, is idempotent (re-entrant sequences keep the group their
        # head-sharded KDA state lives on), and is deterministic across ranks.
        assign_decode_dp_groups(all_candidates)
        # The map decides this wave's node mapping (below), its bindings and
        # its KDA state, so verify agreement BEFORE any of them is derived:
        # _prepare_prefill_batch is already collective, and this is the first
        # all-ranks point after the stamp.
        check_decode_dp_group_plan_identical(all_candidates)

        # Step 3: Select sequences considering per-node host KV capacity.
        # The NCCL gather above and the logging below stay here; the greedy
        # per-node admission is delegated to PrefillScheduler. Kimi-Linear
        # additionally supplies a persistent KDA-state limit: unlike the token
        # cap used later by prepack, a KDA slot remains occupied until the
        # sequence completes or is evicted.
        selection = make_prefill_selection_request(
            all_candidates,
            per_node_host_free,
            num_nodes,
            chunk_size,
            per_rank_sequence_free=per_rank_sequence_free,
            per_node_sequence_free=per_node_sequence_free,
            per_node_host_reclaimable=per_node_host_reclaimable,
        )
        # One reservation per candidate, reused by the rejection below, the
        # reclaim target and the guard state. Independent of free pages, so it
        # survives the post-reclaim `replace(selection, ...)`.
        required_pages = {
            candidate.uuid: PrefillScheduler.required_host_pages(
                candidate, selection
            )
            for candidate in selection.candidates
        }
        # A request whose initial Host reservation exceeds its node's WHOLE pool
        # can never be admitted -- not by this wave, not by any later one, no
        # matter how much is reclaimed. Fail that REQUEST, not the worker: the
        # stall exceptions below leave _prepare_prefill_batch for
        # generate_persistent(), which has no handler for them, so they reach
        # the worker fatal boundary and take every rank down for one oversized
        # prompt. Rank-uniform: per_node_host_total is gathered and the
        # candidate snapshot was digest-checked above, so every rank rejects the
        # same uuids with no further collective.
        rejected_uuids = reject_unsatisfiable_prefill_requests(
            selection, per_node_host_total, required_pages
        )
        if rejected_uuids:
            # The candidate set changed under the snapshot. Rebuild it on the
            # next iteration instead of selecting against removed sequences; the
            # cleared state also resets the no-progress streak, which is correct
            # -- this iteration did make progress.
            admission_state = None
            admission_selection = None
            # Clause C7: this wave selected nothing because oversized QUEUEING
            # requests were failed on the per-request channel, not because a
            # capacity refused the next candidate. Recorded under its own name
            # so the summary never counts it as a capacity verdict. The
            # ``available`` field carries the first rejected request's whole
            # node pool -- the total the rejection compared against.
            first_rejected = next(
                candidate
                for candidate in selection.candidates
                if candidate.uuid == rejected_uuids[0]
            )
            wave_ordinal = record_prefill_binding_cap(
                wave_ordinal=wave_ordinal,
                binding_cap_counts=prefill_binding_cap_counts,
                rank=rank,
                record=PrefillWaveCapRecord(
                    cap=PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
                    candidates_offered=len(selection.candidates),
                    candidates_admitted=0,
                    admitted_prompt_tokens=0,
                    first_blocked_uuid=first_rejected.uuid,
                    first_blocked_node=first_rejected.node_id,
                    first_blocked_needed=required_pages[first_rejected.uuid],
                    first_blocked_available=int(
                        per_node_host_total[first_rejected.node_id]
                    ),
                ),
            )
            return [], PrepareOutcome(
                admission_state=admission_state,
                admission_selection=admission_selection,
                admission_totals=prepared_admission_totals,
                admission_live=admission_live,
                reservation_outcome=reservation_outcome,
                wave_ordinal=wave_ordinal,
            )
        wave_selection = PrefillScheduler.select_prefill_wave(selection)
        prefill_batch = list(wave_selection.admitted_uuids)
        # The in-wave prefix pool releases every cross-wave lookup hit and
        # recomputes it (_plan_prefill_pool_wave), so a hit saves no Host pages
        # there: discounting it over-admits, and the allocation fails once the
        # retained prefixes are all pinned by live sequences. Those retained
        # pages are reclaimable instead.
        pool_mode = prefill_prefix_pool_enabled()
        if (
            enable_prefix_cache and selection.candidates and not pool_mode
            and per_rank_sequence_free is None
            and per_node_sequence_free is None
        ):
            # A cached prefix already occupies Host pages, so charging a hit its
            # full reservation lets one full-cost prompt fill the wave while
            # cheap hits wait (one sequence per wave under tight Host KV).
            # Estimate on each node leader and select with the discount whenever
            # any candidate has a hit; the actual lookup and attach still happen
            # in _config_prefill_for_batch. EVICTED prompts are reconstructed
            # there, so retain their existing full-page path.
            from batchgen.prefix_reuse.prefill import (
                estimate_prefix_cached_pages_for_prefill,
            )
            estimated_values = [0] * (len(selection.candidates) + 1)
            if local_rank == 0:
                try:
                    for index, candidate in enumerate(selection.candidates):
                        if candidate.node_id != report_node or candidate.is_evicted:
                            continue
                        seq = global_batch.get_sequence(candidate.uuid)
                        estimated_values[index] = estimate_prefix_cached_pages_for_prefill(
                            coordinator=prefix_cache_coordinator,
                            namespace_digest=(
                                prefix_cache_runtime_config.namespace_digest
                            ),
                            prompt_token_ids=trajectory_tokens(
                                seq, length=seq.prompt_length
                            ).tolist(),
                            page_size_tokens=(
                                prefix_cache_runtime_config.group_specs[0]
                                .raw_page_tokens
                            ),
                        )
                except Exception:
                    logging.exception("[PREFIX_CACHE] admission estimate failed")
                    estimated_values[-1] = 1
            estimated = torch.tensor(
                estimated_values, dtype=torch.int64,
                device=torch_device,
            )
            dist.all_reduce(estimated, op=dist.ReduceOp.MAX)
            if int(estimated[-1].item()):
                raise RuntimeError("prefix cache admission estimate failed on a worker")
            cached_pages = estimated[:-1].tolist()
            if any(cached_pages):
                estimated_selection = replace(
                    selection,
                    candidates=tuple(
                        replace(candidate, cached_prefix_pages=int(cached_pages[index]))
                        for index, candidate in enumerate(selection.candidates)
                    ),
                )
                wave_selection = PrefillScheduler.select_prefill_wave(
                    estimated_selection
                )
                prefill_batch = list(wave_selection.admitted_uuids)
        # Admission reclaim targets what the persistent sequence-slot limits
        # (Kimi-K3/Kimi-Linear KDA state) would admit with a fully reclaimed
        # Host pool. Without slot limits that is every candidate, i.e. the
        # previous trigger. A slot-limited model used to be excluded outright,
        # so retained prefixes filled its Host pool and every later wave
        # selected zero sequences forever with nothing ever evicted.
        slot_admissible = PrefillScheduler.slot_admissible_candidates(selection)
        # Split the slot-admissible set into what this node's pool can hold at all
        # and what it can never hold, from the GATHERED totals rather than a
        # rank-local stats read, so every rank enters the branch below -- and
        # raises its stall -- on one shared verdict. A node whose leader reported
        # no total (-1) counts as "unknown", never as a zero-page pool.
        def _fits(candidate) -> bool:
            total = per_node_host_total[candidate.node_id]
            return total < 0 or required_pages[candidate.uuid] <= total

        # The reclaim has to buy room for the next candidate the pool CANNOT
        # take yet, so exclude the ones this wave already admitted: in pool mode
        # the trigger fires while part of the set is in, and targeting the head
        # of the whole set would evict for a sequence already admitted.
        admitted_uuids = set(prefill_batch)
        fitting_requirements = [
            required_pages[candidate.uuid] for candidate in slot_admissible
            if candidate.node_id == report_node
            and candidate.uuid not in admitted_uuids
            and _fits(candidate)
        ]
        any_node_can_fit = any(_fits(c) for c in slot_admissible)
        reclaim_outcome = (0, 0)
        if (
            enable_prefix_cache
            and slot_admissible
            and (
                len(prefill_batch) < len(slot_admissible) if pool_mode
                else not prefill_batch
            )
        ):
            if not any_node_can_fit:
                # Every slot-admissible candidate needs more than its node's whole
                # pool. Oversized QUEUEING requests were already failed one by one
                # above, so what is left is an EVICTED sequence that no longer fits
                # a pool it did fit once: an engine invariant violation, not a bad
                # request. Raised before this branch's first collective, on a
                # verdict every rank computed from the same gathered totals.
                raise PrefillAdmissionStalled(
                    "no prefix-cache request fits the total Host KV pool: "
                    + describe_prefill_admission_blockers(
                        selection, admission_totals
                    )
                )
            # No candidate fits even after a non-mutating prefix estimate.
            # Reclaim against the original full-page requirement so a later lookup
            # miss cannot make the allocation unsafe, and only as far as the head
            # of the priority order needs (prefill_reclaim_target_pages):
            # reclaiming for the whole admissible set evicts retained prefixes
            # this wave will not use, and every one of them is a hot prefix a
            # later prompt has to recompute.
            from batchgen.prefix_reuse.eviction import (
                EvictedPageRecorder,
                reclaim_prefix_pages_for_host_admission,
                retire_node_frontiers,
            )
            failure = 0
            updated_local_free = -1
            # A reclaim moves pages from reclaimable to free. Re-report BOTH, or
            # the refreshed budget below counts the released pages twice.
            updated_local_releasable = -1
            local_frontier_hook = trajectory_frontier_eviction_hook()
            reclaimed_pages = EvictedPageRecorder(local_frontier_hook)
            if local_rank == 0:
                try:
                    worker_view = core_engine.host_paged_kv_worker_view
                    stats = worker_view.get_stats()
                    updated_local_free = int(stats.num_free_pages)
                    required, page_target = prefill_reclaim_target_pages(
                        fitting_requirements=fitting_requirements,
                        free_pages=updated_local_free,
                    )
                    if required:
                        _core_mod = native_core_engine
                        if _core_mod is None:
                            from batchgen.native_loader import core_engine as _core_mod
                        released = reclaim_prefix_pages_for_host_admission(
                            core_engine_module=_core_mod,
                            coordinator=prefix_cache_coordinator,
                            worker_views_by_group=host_views_by_group(),
                            group_id=0,
                            page_target=page_target,
                            max_scan_nodes=prefix_cache_runtime_config.max_nodes,
                            frontier_hook=reclaimed_pages,
                        )
                        updated_local_free = get_host_kv_free_pages()
                        updated_local_releasable = (
                            prefix_cache_coordinator.count_releasable_pages(0)
                        )
                        logging.info(
                            "[PREFIX_CACHE] admission reclaimed %s Host pages on node %s "
                            "(free=%s, target=%s)",
                            released, report_node, updated_local_free, required,
                        )
                        if prefix_cache_debug_stats:
                            emit_prefix_cache_metric(
                                "prefix_reclaim",
                                reason="host_admission",
                                node=int(report_node),
                                page_target=int(page_target),
                                released_pages=int(released),
                                **prefix_host_resource_fields(),
                            )
                except Exception:
                    logging.exception("[PREFIX_CACHE] admission eviction failed")
                    failure = 1
            failed = torch.tensor(
                [failure, reclaimed_pages.page_count],
                dtype=torch.int64, device=torch_device,
            )
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if int(failed[0].item()) != 0:
                raise RuntimeError("prefix cache admission eviction failed on a worker")
            reclaimed_page_count = int(failed[1].item())
            reclaim_outcome = (1, reclaimed_page_count)
            # The leader already retired its own frontiers inside the release.
            # Any other rank of the node may own frontier records standing on
            # the reclaimed pages (G=1, or several serve groups per node), so
            # every rank runs its own hook on its node's reclaimed map.
            frontier_failure = 0
            if reclaimed_page_count != 0:
                gathered_reclaims = [None] * world_size
                dist.all_gather_object(
                    gathered_reclaims,
                    (
                        report_node,
                        reclaimed_pages.pages_by_group
                        if local_rank == 0 else None,
                    ),
                )
                if local_rank != 0:
                    try:
                        retire_node_frontiers(
                            gathered=gathered_reclaims,
                            node_id=report_node,
                            frontier_hook=local_frontier_hook,
                        )
                    except Exception:
                        logging.exception(
                            "[PREFIX_CACHE] frontier retirement after admission "
                            "reclaim failed"
                        )
                        frontier_failure = 1
            updated = torch.tensor(
                [
                    report_node, updated_local_free, frontier_failure,
                    updated_local_releasable,
                ],
                dtype=torch.int64, device=torch_device,
            )
            gathered = [torch.zeros_like(updated) for _ in range(world_size)]
            dist.all_gather(gathered, updated)
            if any(int(item[2].item()) != 0 for item in gathered):
                raise RuntimeError(
                    "trajectory frontier retirement after admission reclaim "
                    "failed on a worker"
                )
            for item in gathered:
                node, free = int(item[0].item()), int(item[1].item())
                if free >= 0:
                    per_node_host_free[node] = free
                releasable = int(item[3].item())
                if releasable >= 0:
                    per_node_host_reclaimable[node] = releasable
            selection = replace(
                selection,
                per_node_host_free=tuple(per_node_host_free),
                per_node_host_reclaimable=tuple(per_node_host_reclaimable),
            )
            wave_selection = PrefillScheduler.select_prefill_wave(selection)
            prefill_batch = list(wave_selection.admitted_uuids)
            if not prefill_batch and not admission_live:
                # Nothing is live on ANY rank, so nothing will decode, complete, or
                # free a page or a slot: an empty wave here would repeat forever.
                raise PrefillAdmissionStalled(
                    "prefix cache prefill admission made no progress after "
                    "eviction with no live sequence: "
                    + describe_prefill_admission_blockers(
                        selection, admission_totals
                    )
                )

        # Rank-uniform admission state for the scheduler loop's no-progress guard
        # (PrefillProgressGuard). Every component is gathered, reduced, or derived
        # from the digest-checked candidate snapshot, and the set is wide enough to
        # separate a recoverable wait from a true stall: free AND total pages, the
        # slot vectors, the candidate IDENTITIES with their required pages (a count
        # alone cannot see one candidate swapped for another), the per-node
        # prefix-cache pressure counters that move while a load or an attachment
        # release is in flight, this wave's reclaim outcome, and the reduced live
        # bit. The scheduler loop folds the Host reservation outcome in on top
        # (_prefill_admission_guard_state).
        admission_state = (
            tuple(per_node_host_free),
            tuple(per_node_host_total),
            None if per_rank_sequence_free is None else tuple(per_rank_sequence_free),
            None if per_node_sequence_free is None else tuple(per_node_sequence_free),
            tuple(
                (
                    candidate.uuid,
                    candidate.node_id,
                    candidate.is_evicted,
                    required_pages[candidate.uuid],
                )
                for candidate in selection.candidates
            ),
            tuple(per_node_prefix_pressure),
            reclaim_outcome,
            admission_live,
        )
        admission_selection = selection

        if rank == 0:
            n_evicted = sum(
                1 for u in prefill_batch
                if global_batch.get_sequence(u).status == SequenceStatus.EVICTED
            )
            logging.info(
                f"[PREFILL] Selected {len(prefill_batch)} sequences "
                f"({n_evicted} recompute from eviction)"
            )

        # Clause C7: record THIS wave's binding cap -- the record of the final
        # selection the wave actually uses (initial, prefix-estimate, or
        # post-reclaim), produced by that selection's own exit path.
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=prefill_binding_cap_counts,
            rank=rank,
            record=wave_selection.cap_record,
        )

        return prefill_batch, PrepareOutcome(
            admission_state=admission_state,
            admission_selection=admission_selection,
            admission_totals=prepared_admission_totals,
            admission_live=admission_live,
            reservation_outcome=reservation_outcome,
            wave_ordinal=wave_ordinal,
        )

    def _config_prefill_for_batch(
        self, prefill_uuids: List[str], *, token_cap: int,
        attn_group_size: int,
        live_phase_key, pending_kv_append_tasks, phase_k3_prefill_profile,
        phase_prefill_debug, prefix, traj, uuid_to_local_map,
        enable_prefix_cache, global_batch, local_rank, parallel_manager,
        query_book, rank, torch_device, world_size,
        assign_decode_dp_groups, bind_local_sequence_to_query_book,
        check_local_binding_matches_group, desired_phase_key,
        install_prefill_weight_copy_pipeline, log_phase_memory_ledger,
        log_prefill_entry_hbm, measure_prefill_prefix_kv_budget,
        mirror_group_host_kv, owns_local_sequence, persistent_phase_enabled,
        request_phase_instance_reuse, sync_prefill_moe_rank_counts,
        trajectory_commit_requested, trajectory_slot, transition_phase,
        wait_pending_kv_append_tasks, set_phase,
    ) -> None:
        """Configure prefill phase for a batch of sequences."""
        # Worker state and bound operations arrive as explicit keyword-only inputs.
        start_time = time.perf_counter()
        desired_key = desired_phase_key(
            "prefill", wave_uuids=tuple(prefill_uuids)
        )
        prefill_sequences = [
            global_batch.get_sequence(uuid)
            for uuid in prefill_uuids
            if global_batch.get_sequence(uuid) is not None
        ]
        # The per-wave debug view must be read from the published state
        # (invariant pinned by test_kimi_k3_prefill_profile_scope); this
        # stage consumes none of its flags, so the value is discarded.
        _prefill_debug = phase_prefill_debug()
        prefill_profile_enabled = phase_k3_prefill_profile()
        persistent = persistent_phase_enabled()
        if not persistent:
            request_phase_instance_reuse()
        if rank == 0:
            logging.info(
                f"[PREFILL] Configuring prefill phase for {len(prefill_uuids)} sequences"
            )

        in_decode = global_batch.get_sequences_by_status(SequenceStatus.IN_DECODE)
        on_hold = global_batch.get_sequences_by_status(SequenceStatus.ON_HOLD)
        prefilling = global_batch.get_sequences_by_status(SequenceStatus.PREFILLED)
        if (in_decode or on_hold) and BATCHGEN_CB_DEBUG:
            logging.debug(
                f"Rank {rank}: _config_prefill_for_batch called while "
                f"{len(in_decode)} IN_DECODE, {len(on_hold)} ON_HOLD, {len(prefilling)} PREFILLED sequences exist. "
                "This is a decode-to-prefill transition."
            )
            for uuid in (in_decode + on_hold)[:5]:
                seq = global_batch.get_sequence(uuid)
                logging.debug(
                    f"Rank {rank}: Affected seq {seq.uuid[:8]}: "
                    f"status={seq.status.name}, decoded_len={seq.decoded_length}, "
                    f"ctx_len={seq.current_context_length}, gpu_pages={seq.gpu_pages_allocated}, "
                    f"had_initial={seq.had_initial_gpu_reservation}"
                )

        if pending_kv_append_tasks:
            logging.info(
                f"Rank {rank}: Flushing {len(pending_kv_append_tasks)} pending KV append tasks before prefill config"
            )
            wait_pending_kv_append_tasks()
            torch.cuda.synchronize(torch_device)

        assign_decode_dp_groups(prefill_uuids)
        if live_phase_key != desired_key:
            log_prefill_entry_hbm("BEFORE")
        phase_changed, resumed = transition_phase(desired_key)
        if phase_changed:
            log_prefill_entry_hbm("AFTER")
        if phase_changed and not resumed:
            log_phase_memory_ledger("after_configure_prefill")
        if phase_changed:
            set_phase("prefill")
            if enable_prefix_cache:
                measure_prefill_prefix_kv_budget()
            install_prefill_weight_copy_pipeline(prefill_profile_enabled)
        else:
            # phase_enter readies the instance for the first wave of a phase;
            # admit prepares every later wave of the same live phase.
            parallel_manager.admit(
                desired_key, AdmitContext(uuids=list(prefill_uuids))
            )

        if phase_changed and not persistent and prefill_profile_enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(local_rank)

        if (
            not persistent
            and hasattr(parallel_manager, "prefill_uses_resident_ep")
            and parallel_manager.prefill_uses_resident_ep()
        ):
            local_lengths = [
                int(seq.prompt_length)
                for seq in prefill_sequences
                if owns_local_sequence(seq)
            ]
            use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"
            predicted_batches, _ = build_prefill_micro_batches(
                local_lengths,
                token_cap,
                l2_balance=use_l2,
            )
            local_max_tokens = max(
                (
                    sum(local_lengths[start:end])
                    for start, end in predicted_batches
                ),
                default=0,
            )
            moe_ntp = sync_prefill_moe_rank_counts(
                local_max_tokens,
                reason="prefill_output_preallocate",
            )
            parallel_manager.prepare_resident_ep_prefill_output(
                world_size * moe_ntp
            )

        # STEP 3: Prepare evicted sequences for re-entry (before host KV allocation)
        #
        # The phase transition and manager admission are complete above. The
        # remaining body prepares metadata and binds this wave's local rows.

        #
        # Split into two loops:
        #   (a) All-ranks scalar metadata update (runs on every rank using
        #       fields already synchronized via Phase 4.C of the eviction
        #       boundary and via _sync_sequence_metadata).
        #   (b) Validate the retained trajectory and clear the legacy marker.
        #
        # The previous single-loop version ran both steps gated on
        # evicted_token_ids — which is an owner-only tensor — so non-owning
        # ranks silently skipped the scalar updates and held stale values
        # for decoded_length / reentry_decoded_baseline / max_decode_length
        # until the next _sync_sequence_metadata call.

        # (a) All-ranks scalar metadata update for re-entering sequences.
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            # total_decoded_before_eviction > 0 identifies sequences that have
            # been evicted at least once and are now re-entering. This field is
            # synced across ranks, unlike evicted_token_ids which is owner-only.
            if seq.total_decoded_before_eviction == 0:
                continue

            # seq.prompt_length and seq.current_context_length were already
            # updated to the new reconstructed length by Phase 4.C of the
            # eviction boundary and synced to all ranks.

            # Baseline = accumulated historical output length carried forward
            # into decoded_tokens. With the Phase 4.C cascade fix, this is
            # exactly (prompt_length - original_prompt_length) = sum of new
            # decoded counts across all past cycles.
            n_old = _reentry_history_length(
                seq.prompt_length, seq.original_prompt_length,
                seq.original_max_decode_length,
            )
            # Fail loud where the corrupted state is produced: the rebase
            # below rebuilds the context identity from n_old, so a history
            # length that does not match the reconstructed prompt would be
            # silently absorbed here and only surface later in
            # validate_metadata, far from the cause.
            if n_old != seq.prompt_length - seq.original_prompt_length:
                raise ValueError(
                    f"[REENTRY_HISTORY] sequence {uuid}: reconstructed "
                    f"history length {n_old} != prompt_length "
                    f"({seq.prompt_length}) - original_prompt_length "
                    f"({seq.original_prompt_length}) = "
                    f"{seq.prompt_length - seq.original_prompt_length}"
                )
            seq.rebase_decoded_length(n_old)
            seq.reentry_decoded_baseline = n_old

            # decoded_length is cumulative across eviction/re-entry cycles, so
            # max_decode_length must remain the absolute per-request completion
            # cap. Compute remaining budget as
            # original_max_decode_length - decoded_length at call sites instead
            # of storing a relative value here.
            seq.max_decode_length = seq.original_max_decode_length

            # Reset completion flags — the sequence may have hit EOS in its
            # previous decode cycle before being evicted. Without this reset,
            # _sync_completion_status_tensor falsely detects the re-entering
            # sequence as completed (stale eos_reached=True), calls
            # _report_completion (popping local_map), but the PREFILLED→COMPLETED
            # status transition fails (invalid), leaving a zombie: PREFILLED
            # status with no local_map entry, invisible to the boundary load
            # mechanism (which iterates local_map), stuck for the entire decode
            # cycle until _prepare_decode_batch picks it up → CRITICAL error.
            seq.eos_reached = False
            if hasattr(seq, '_rep_detected'):
                seq._rep_detected = False

        # (b) The trajectory is already the source of truth. Host-KV eviction
        # releases only KV pages; it must not reconstruct or copy a second token
        # buffer. Validate the retained trajectory and clear the legacy handoff
        # marker so old callers cannot accidentally reintroduce dense storage.
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            if seq.total_decoded_before_eviction == 0:
                continue
            prev_decoded = seq.total_decoded_before_eviction
            seq.log_event(SeqEvent.REENTRY_START, rank,
                f"new_prompt_len={seq.prompt_length}, prev_decoded={prev_decoded}")
            if traj.trajectory_book is None or not traj.trajectory_book.has_sequence(uuid):
                raise QueryBookPoolCapacityError(
                    f"Rank {rank}: re-entry of {uuid[:8]} has no trajectory slot"
                )
            seq_trajectory_slot = trajectory_slot(seq)
            trajectory_length = traj.trajectory_book.metadata(seq_trajectory_slot).token_length
            if trajectory_length < seq.prompt_length:
                raise RuntimeError(
                    f"Rank {rank}: trajectory for {uuid[:8]} is shorter than "
                    f"re-entry prompt ({trajectory_length} < {seq.prompt_length})"
                )
            # Record the replayed prompt boundary and make the local QueryBook
            # metadata agree with the scalar effective prompt length. No token bytes
            # are copied: the trajectory already contains this prefix.
            traj.trajectory_book.begin_reentry_turn(
                seq_trajectory_slot, prompt_length=seq.prompt_length
            )
            # Clear the legacy owner-only tensor marker. No token copy occurs.
            seq.evicted_token_ids = None

            # Recreate query_book entry for this rank's evicted sequences (Q4).
            # G>1 binds the row on all G ranks of its serve group, and each of
            # them decodes from its own query_book, so every holder must rebuild
            # the entry — not just assigned_rank. The group id an evicted re-entry
            # lost is already restored by the _assign_decode_dp_groups call at the
            # top of this method. G==1: the same single rank as before.
            if owns_local_sequence(seq) and uuid in uuid_to_local_map:
                refresh_query_book_entry(
                    uuid, seq,
                    query_book=query_book,
                    local_of=uuid_to_local_map.get,
                )

            logging.info(
                f"Rank {rank}: Prepared EVICTED seq {uuid[:8]} for re-entry: "
                f"new_prompt={seq.prompt_length}, prev_decoded={prev_decoded}, "
                f"remaining_decode={seq.max_decode_length}, kv_budget={seq.kv_token_budget}"
            )

        # STEP 3.5 (Option 1, CORE): (re)assign the serve-group before binding.
        # Idempotent for fresh admits (already grouped at admission); RE-groups
        # evicted re-entries (whose decode_dp_group was cleared on eviction) so
        # the group predicate below binds them on all G ranks. No-op for G==1.
        assign_decode_dp_groups(prefill_uuids)

        # STEP 4: Bind local rows for sequences this rank serves.  Host-KV pages
        # were reserved and committed before IN_PREFILL was published, so this
        # phase must not perform another allocator mutation.
        my_prefill_uuids = []
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            if owns_local_sequence(seq):
                my_prefill_uuids.append(uuid)
                # Add to local maps if not already present (for new sequences)
                if uuid not in uuid_to_local_map:
                    new_local_idx = bind_local_sequence_to_query_book(uuid)
                    logging.debug(
                        f"Rank {rank}: Added new sequence {uuid[:8]}... to local maps "
                        f"(local_idx={new_local_idx})"
                    )
        if rank == 0:
            logging.debug(
                "[PREFILL] Host KV reservation already committed before phase config"
            )
        # The rows bound above are the rows this wave's prefill computes, and
        # the prefill forward is what creates each row's KDA state item. Catch
        # a binding that disagrees with the group map here, before the forward,
        # so the error names the seam instead of the decode step that misses
        # the state item.
        check_local_binding_matches_group(prefill_uuids, "prefill config")

        # Reached by EVERY rank — including ranks that serve no sequence this
        # wave — so the gather inside stays aligned. No-op for G==1; for G>1 it
        # hands the leader's page tables, prefix metadata and pool segment
        # pages to the rest of its serve group.
        #
        # M3 Slice 1c rides this same gather when the trajectory flag is on and
        # the group is head-sharded: the leader's G-wide snapshot arenas and
        # its frontier hits travel with the page tables, so no new collective
        # is introduced. The predicate is broadcast-identical (the flag is on
        # the batch's own sequences and the batch is replicated), so every rank
        # reaches the gather with the same expectation.
        traj.reset_pass_mirror()
        mirror_trajectory = (
            attn_group_size > 1
            and enable_prefix_cache
            and trajectory_commit_requested(
                [
                    global_batch.get_sequence(uuid)
                    for uuid in prefill_uuids
                ]
            )
        )
        mirror_group_host_kv(
            my_prefill_uuids,
            prefix.prefix_sequence_states,
            trajectory=mirror_trajectory,
        )

        if rank == 0:
            logging.info(f"[PREFILL] Config completed: {(time.perf_counter() - start_time)*1000:.1f}ms")


def install_prefill_weight_copy_pipeline(
    prefill_profile_enabled: bool,
    *,
    rank: int,
    world_size: int,
    local_rank: int,
    local_world_size: int,
    core_engine,
    parallel_manager,
    weight_passes,
    cross_transport,
    weight_copy_task,
    streamed_sp8_h2d_installed: bool,
    streamed_sp8_weight_copy_fingerprint,
    weight_copy_task_fingerprint: Callable[[object], object],
    uninstall_replica_transport: Callable[[], None],
    install_replica_transport: Callable[[], object],
) -> Tuple[bool, Optional[object]]:
    """Point the H2D copy engine at the prefill weight-copy schedule.

    Returns ``(streamed_sp8_h2d_installed, streamed_sp8_weight_copy_fingerprint)``
    for the worker to bind after the pipeline install completes.
    """
    streamed_sp8 = (
        hasattr(parallel_manager, "prefill_uses_streamed_sp8")
        and parallel_manager.prefill_uses_streamed_sp8()
    )
    sp8_reentry = streamed_sp8 and streamed_sp8_h2d_installed
    weight_passes.close()
    core_engine.stop_h2d_worker()
    cross_transport.stop()
    uninstall_replica_transport()
    fingerprint = weight_copy_task_fingerprint(weight_copy_task)
    if sp8_reentry:
        if fingerprint != streamed_sp8_weight_copy_fingerprint:
            raise RuntimeError(
                f"Rank {rank}: streamed-SP8 weight-copy schedule "
                "changed after the H2D pipeline was installed; the "
                "distributed weight schedule no longer matches the rebuilt task"
            )
    if not sp8_reentry:
        core_engine.reset_prefill_buffer()
    core_engine.reset_weight_stream_profile(prefill_profile_enabled)
    parallel_manager.reset_prefill_profile(prefill_profile_enabled)
    core_engine.set_weight_copy_queue(weight_copy_task)
    if not streamed_sp8 and any(weight_copy_task.values()):
        install_replica_transport()
    if streamed_sp8 and any(weight_copy_task.values()):
        cross_transport.install_plan(
            parallel_manager, weight_copy_task, rank, world_size,
            local_rank, local_world_size,
        )
        if (
            cross_transport.plan is not None
            and getattr(
                parallel_manager, "cross_seam_enabled", None
            ) is not None
            and parallel_manager.cross_seam_enabled()
        ):
            if install_replica_transport():
                core_engine.replica_cross_enable()
                cross_transport.start(
                    parallel_manager, weight_copy_task, core_engine,
                    rank, local_rank,
                )
    if any(weight_copy_task.values()):
        core_engine.start_h2d_worker()
    return streamed_sp8, (fingerprint if streamed_sp8 else None)


def install_prefill_prepack_metadata(
    attn_wrapper_cls,
    attn_wrapper_base_cls,
    phase_state,
    batch_cu_seqlens,
    batch_max_seqlen,
    batch_num_seqs,
    batch_seq_lengths,
    batch_position_ids_flat,
    batch_spans,
    prefix_materialization,
    batch_full_seq_lengths,
    batch_compute_cached,
    batch_attached_tokens,
) -> None:
    """Install one prepacked micro-batch's metadata on the attention wrappers."""
    phase_state.bind_prepack(
        attn_wrapper_cls,
        prepack_mode=True,
        prepack_cu_seqlens=batch_cu_seqlens,
        prepack_max_seqlen=batch_max_seqlen,
        prepack_num_sequences=batch_num_seqs,
        prepack_seq_lengths=batch_seq_lengths,
    )
    phase_state.bind_step(
        attn_wrapper_cls,
        position_ids=batch_position_ids_flat,
        cur_batch=prefill_sequence_spans_to_global_seq_ids(batch_spans),
    )
    phase_state.bind_prepack(
        attn_wrapper_base_cls,
        prepack_mode=True,
        prepack_cu_seqlens=batch_cu_seqlens,
        prepack_max_seqlen=batch_max_seqlen,
        prepack_num_sequences=batch_num_seqs,
        prepack_seq_lengths=batch_seq_lengths,
        prepack_full_seq_lengths=(
            batch_full_seq_lengths
            if prefix_materialization is not None
            else None
        ),
        prepack_compute_cached_tokens=(
            batch_compute_cached
            if prefix_materialization is not None
            else None
        ),
        prepack_attached_tokens=(
            batch_attached_tokens
            if prefix_materialization is not None
            else None
        ),
        prefill_prefix_materialization=prefix_materialization,
    )
    phase_state.bind_step(
        attn_wrapper_base_cls,
        position_ids=batch_position_ids_flat,
        cur_batch=attn_wrapper_base_cls.current_phase_state().cur_batch,
    )
