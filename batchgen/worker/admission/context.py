"""Frozen inputs and outcomes for worker admission.

Responsibility: Bundle rank facts, scheduling inputs, phase contexts and wait results in frozen records.
Owns: None (stateless).
Depends on: Caller-supplied rank and phase data.
Out of scope: Mutating referenced state or making admission decisions.
"""

from __future__ import annotations

# Declared contract, checked against this module's source by
# tests/worker/test_admission_module_contracts.py: what this module reads
# off the objects it is given, what it writes on them directly, what it
# writes on an object it reached THROUGH one of them, what it mutates in
# place, and the orderings it relies on. A change here that the source
# does not match, or a source change this does not cover, fails that test.
MODULE_CONTRACT = {
    "purpose": (
        "Define frozen typed context bundles (RankFacts, SchedulingState, "
        "DecodePhaseContext, PrefillPhaseContext) passed across worker seams."
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.contracts.decode_step",),
    "reads": (),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "nothing: the bundles are frozen and hold no behaviour.",
    ),
}

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from batchgen.contracts.decode_step import SequenceLifecycleObserver


@dataclass(frozen=True)
class RankFacts:
    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    rank_ctx: Optional[Any]
    attn_tp_size: int
    device: Any
    page_size: int
    enable_prefix_cache: bool
    enable_host_kv_eviction: bool
    host_kv_chunk_size: int
    prefix_cache_debug_stats: bool = False
    shared_prefix_admission: bool = True
    max_step_tokens: int = 1
    crossing_reserve_pages: int = 0
    draft_kv_pages_per_seq: int = 0


@dataclass(frozen=True)
class SchedulingState:
    pool: Any
    seq_table: Any
    trajectories: Any
    prefix: Any = None


@dataclass(frozen=True)
class DecodePhaseContext:
    facts: RankFacts
    sched: SchedulingState
    gpu_kv: Optional[Any]
    host_view: Optional[Any]
    core_engine: Optional[Any]
    gpu_resident: Optional[Any]
    prefix_coordinator: Optional[Any]
    prefix_runtime: Optional[Any]
    chunk_sizer: Optional[Any]
    lifecycle_observer: Optional[SequenceLifecycleObserver] = None
    parallel_manager: Optional[Any] = None
    host_view_aux: Optional[Any] = None


@dataclass(frozen=True)
class PrefillPhaseContext:
    """State the prefill admission selection reads, frozen per call.

    ``facts`` and ``sched`` are the same objects the decode context carries:
    one rank identity, one pool, one sequence table, one trajectory store.
    ``prefix`` is the worker's shared prefix-reuse state bundle; the selection
    records the wave's credit decision on it exactly as the worker did.

    The context carries state objects only, never a bound worker method:
    values the worker computes (the candidates' shared-prefix segments) are
    resolved by the delegator and passed as arguments.
    """

    facts: RankFacts
    sched: SchedulingState
    prefix: Any
    # Clause C7: the planner's compute-token budget of one prefill attention
    # group for one wave, and that group's size. The group is the unit the
    # micro-batch planner packs for (its ranks share one plan), so the
    # budget is N of its passes. Both are prefill-phase values (C1/C5),
    # resolved by the worker when it builds this context; no default, so a
    # context without a budget cannot be built.
    wave_compute_tokens: int
    prefill_attn_group_size: int


@dataclass(frozen=True)
class WaitOutcome:
    num_tasks: int
    new_deferred_errors: Optional[Tuple[str, ...]] = None
    aborted_for_shutdown: bool = False
