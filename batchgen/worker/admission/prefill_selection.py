"""Responsibility: Select prefill candidates and reserve host KV for a wave.
Owns: Admission snapshots, rejections, collective commit and rollback.
Depends on: Prefill scheduling, prefix state and supplied reservation operations.
Out of scope: Model execution and device pool sizing.

- ``_prefill_candidate_digest`` and ``_make_prefill_selection_request`` build
  the candidate digest and frozen ``PrefillSelectionRequest`` snapshot from
  ``PrefillPhaseContext``.
- ``PrefillPolicy.guard_state`` combines the prefill admission snapshot with
  the wave's Host-KV reservation outcome for the no-progress guard.
- ``PrefillPolicy.plan_unsatisfiable_rejections`` /
  ``apply_unsatisfiable_rejections`` / ``reject_unsatisfiable_requests`` fail
  queueing requests whose initial Host-KV demand exceeds their node's whole
  pool and release their trajectory and local QueryBook slots.
- ``PrefillPolicy.reserve_host_kv`` executes the collective Host-KV prefill
  reservation transaction (prefix attach + reservation plan -> collective
  capacity snapshot -> single bounded reclaim retry -> owner-gated register,
  pool/shared-prefix/private allocation, KDA record reservation -> all-reduce
  consensus -> rollback or scalar commit), returning a frozen
  ``PrefillReservationOutcome`` for the worker to apply.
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
        "Select the next prefill wave candidates under node host-KV budgets "
        "and shared-prefix reservations without mutating worker state."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.distributed.decode_dp_group",
        "batchgen.worker.state.query_slots",
        "batchgen.sequence",
        "batchgen.worker.prefill",
    ),
    "reads": (
        "ctx.facts",
        "ctx.prefill_attn_group_size",
        "ctx.prefix",
        "ctx.sched",
        "ctx.sched.pool.get_sequence",
        "ctx.sched.pool.get_sequence().PAGE_SIZE",
        "ctx.sched.pool.get_sequence().commit_host_reservation",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().share_owned_pages",
        "decode_state.discard_logprob_histories",
        "host_view.allocate_pages_for_sequences",
        "host_view.register_sequences",
        "host_view.release_sequence_pages",
        "host_view.unregister_sequences",
        "kv_engine._collective_prefill_host_capacity_ok",
        "kv_engine._host_views_by_group",
        "kv_engine._prefill_host_reservation_plan",
        "kv_engine._release_prefix_cache_attachments",
        "kv_engine._retry_prefill_host_capacity_after_reclaim",
        "kv_state.host_paged_kv_worker_view",
        "kv_state.host_paged_kv_worker_view.allocate_pages_for_sequences",
        "kv_state.host_paged_kv_worker_view.register_sequences",
        "kv_state.host_paged_kv_worker_view.release_sequence_pages",
        "kv_state.host_paged_kv_worker_view.unregister_sequences",
        "plan[].needed_pages",
        "plan[].pool_total_pages",
        "plan[].uuid",
        "prefill_state.clear_pool_wave",
        "prefill_state.pool_wave",
        "prefill_state.update_admission_state",
        "rank_ctx.rank",
        "response_queue.put",
        "selection.candidates",
        "selection.candidates[].is_evicted",
        "selection.candidates[].node_id",
        "selection.candidates[].uuid",
        "ctx.wave_compute_tokens",
        "shared_segments.get",
    ),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "the candidate digest and selection snapshot are pure functions of the candidates they receive.",
        "unsatisfiable rejection releases trajectory and local QueryBook slots before removing the sequence and publishing updated trajectory capacity.",
        "host-KV reservation keeps the collective capacity check after prefix attach/plan, runs at most one bounded reclaim retry when capacity_rows is not None and enable_prefix_cache is on, runs register/allocate only for owner_requests, gathers consensus via dist.all_reduce(MIN), and commits sequence reservation scalars only after every rank agrees.",
    ),
}

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from batchgen.sequence import SequenceStatus
from batchgen.worker.prefill import (
    PrefillCandidate,
    PrefillSelectionRequest,
)


def _prefill_candidate_digest(
    ctx,
    candidate_uuids: List[str],
    *,
    pool: Optional[Any] = None,
) -> int:
    """Digest the inputs the prefill candidate snapshot is derived from.

    Covers identity and ORDER plus every field
    ``_make_prefill_selection_request`` reads, including the two that decide
    a candidate's node (``assigned_rank``, ``decode_dp_group``). Gathered by
    the admission collective so a divergence is named instead of letting one
    rank reclaim, raise, or enter a collective the others do not.
    """
    resolved_pool = pool if pool is not None else ctx.sched.pool
    hasher = hashlib.blake2b(digest_size=7)
    for uuid in candidate_uuids:
        seq = resolved_pool.get_sequence(uuid)
        hasher.update(
            f"{uuid}:{int(seq.status)}:{seq.global_idx}:{seq.prompt_length}:"
            f"{seq.kv_token_budget}:{seq.PAGE_SIZE}:{seq.assigned_rank}:"
            f"{seq.decode_dp_group}:"
            f"{getattr(seq, 'prefill_order', None)};".encode()
        )
    return int.from_bytes(hasher.digest(), "little")


def _make_prefill_selection_request(
    ctx,
    all_candidates: List[str],
    shared_segments: Optional[Dict[str, Tuple[Tuple[int, int], ...]]],
    per_node_host_free: List[int],
    num_nodes: int,
    chunk_size: int,
    *,
    per_rank_sequence_free=None,
    per_node_sequence_free=None,
    per_node_host_reclaimable=None,
    per_node_host_total=None,
    kda_record_pages: Optional[int] = None,
    rank_ctx: Optional[Any] = None,
    pool: Optional[Any] = None,
    prefix_reuse: Optional[Any] = None,
    traj_store: Optional[Any] = None,
    kv_state: Optional[Any] = None,
    prefill_state: Optional[Any] = None,
    enable_prefix_cache: Optional[bool] = None,
    pool_enabled: Any = False,
    model_context_length: Optional[int] = None,
    core_engine: Optional[Any] = None,
    parallel_manager: Optional[Any] = None,
    free_rank_placement: bool = False,
) -> PrefillSelectionRequest:
    """Snapshot the candidate metadata `select_prefill_batch` consumes."""
    resolved_pool = pool if pool is not None else ctx.sched.pool
    resolved_prefix = prefix_reuse if prefix_reuse is not None else ctx.prefix
    resolved_traj = traj_store if traj_store is not None else (
        ctx.sched.trajectories if ctx is not None else None
    )
    resolved_rank_ctx = rank_ctx if rank_ctx is not None else ctx.facts.rank_ctx
    resolved_attn_tp = (
        resolved_rank_ctx.decode_group_size
        if rank_ctx is not None
        else ctx.facts.attn_tp_size
    )
    resolved_local_world_size = (
        resolved_rank_ctx.local_world_size
        if rank_ctx is not None
        else ctx.facts.local_world_size
    )
    resolved_enable_prefix = (
        enable_prefix_cache
        if enable_prefix_cache is not None
        else (ctx.facts.enable_prefix_cache if ctx is not None else False)
    )

    if shared_segments is None:
        shared_segments = resolved_prefix.admission_shared_prefix_segments(
            all_candidates,
            global_batch=resolved_pool,
            traj_store=resolved_traj,
            prefill_state=prefill_state,
            enable_prefix_cache=resolved_enable_prefix,
            pool_enabled=pool_enabled,
        )
    if kda_record_pages is None:
        kda_record_pages = (
            resolved_traj.kda_record_pages_per_sequence(
                rank_ctx=resolved_rank_ctx,
                kv_state=kv_state,
                prefix_reuse=resolved_prefix,
                model_context_length=model_context_length,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
            if resolved_traj is not None
            else 0
        )

    resolved_prefix.note_wave_credit(bool(shared_segments))
    # Clause C7: every wave is formed against the planner's budget.
    wave_budget = int(ctx.wave_compute_tokens)
    if wave_budget <= 0:
        raise RuntimeError(
            "prefill wave formation needs the planner's positive "
            f"compute-token budget, got {wave_budget}")
    candidates = []
    for uuid in all_candidates:
        seq = resolved_pool.get_sequence(uuid)
        # The attached cached prefix is restored, not computed (clause C7).
        prefix_state = resolved_prefix.prefix_sequence_states.get(seq.global_idx)
        cached_tokens = (
            int(prefix_state.compute_cached_tokens)
            if prefix_state is not None else 0
        )
        seq_node = resolved_rank_ctx.node_of(seq.assigned_rank)
        G = resolved_attn_tp
        if G > 1:
            if seq.decode_dp_group is None:
                raise RuntimeError(
                    f"sequence {uuid[:8]} has no decode_dp_group before "
                    "TP prefill selection"
                )
            from batchgen.distributed.decode_dp_group import host_kv_owner_rank
            seq_node = resolved_rank_ctx.node_of(
                host_kv_owner_rank(seq.decode_dp_group, G)
            )
        candidates.append(PrefillCandidate(
            uuid=uuid,
            assigned_rank=seq.assigned_rank,
            node_id=seq_node,
            is_evicted=(seq.status == SequenceStatus.EVICTED),
            global_idx=seq.global_idx,
            total_decoded_before_eviction=getattr(
                seq, "total_decoded_before_eviction", 0
            ),
            prompt_length=seq.prompt_length,
            kv_token_budget=seq.kv_token_budget,
            page_size=seq.PAGE_SIZE,
            # G>1 no longer replicates the reservation: only the serve-group
            # leader (_owns_host_kv) registers / allocates in the per-node
            # shared host region and the other G-1 ranks mirror its page
            # table (_mirror_group_host_kv), so one admitted sequence costs
            # the node allocator exactly one copy of req_pages.
            host_kv_replication_factor=1,
            prefill_order=getattr(seq, "prefill_order", None),
            shared_prefix_segments=shared_segments.get(uuid, ()),
            # Clause C7: what this candidate's prefill computes (prompt
            # minus the prefix restored from cache).
            computed_tokens=max(0, int(seq.prompt_length) - cached_tokens),
            # The same re-entry test the wave placement pins by
            # (``_assign_ranks_for_prefix_sharing``): the rank holding the
            # sequence's Host KV is the one that must prefill it.
            rank_pinned=(
                seq.status == SequenceStatus.EVICTED
                or getattr(seq, "evicted_token_ids", None) is not None
            ),
        ))
    return PrefillSelectionRequest(
        candidates=tuple(candidates),
        per_node_host_free=tuple(per_node_host_free),
        chunk_size=chunk_size,
        num_nodes=num_nodes,
        gpus_per_node=resolved_local_world_size,
        max_step_tokens=ctx.facts.max_step_tokens,
        crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
        per_rank_sequence_free=(
            tuple(per_rank_sequence_free)
            if per_rank_sequence_free is not None else None
        ),
        per_node_sequence_free=(
            tuple(per_node_sequence_free)
            if per_node_sequence_free is not None else None
        ),
        per_node_host_reclaimable=(
            tuple(per_node_host_reclaimable)
            if per_node_host_reclaimable is not None else None
        ),
        per_node_host_total=(
            tuple(per_node_host_total)
            if per_node_host_total is not None else None
        ),
        # Each admitted sequence also reserves its KDA record pages
        # in the combined host budget.
        kda_record_pages=int(kda_record_pages),
        # Clause C7: every wave is formed against the planner's budget.
        group_compute_token_budget=wave_budget,
        prefill_attn_group_size=int(ctx.prefill_attn_group_size),
        decode_attn_group_size=int(ctx.facts.attn_tp_size),
        free_rank_placement=bool(free_rank_placement),
    )


@dataclass(frozen=True)
class UnsatisfiablePrefillItem:
    """One queueing candidate whose initial Host-KV demand exceeds its node pool."""

    uuid: str
    needed_pages: int
    pool_total_pages: int


@dataclass(frozen=True)
class PrefillReservationOutcome:
    """Worker-bound state updates produced by ``PrefillPolicy.reserve_host_kv``."""

    committed: bool
    reservation_outcome: Optional[str]
    clear_pool_wave: bool


class PrefillPolicy:
    """Stateless prefill admission policy: snapshot, guard, rejection, reservation."""

    @staticmethod
    def guard_state(
        admission_state: Optional[tuple],
        reservation_outcome: Optional[str],
    ) -> Optional[tuple]:
        """Combine the prefill admission snapshot with the wave's outcome.

        ``None`` (no candidates) stays ``None``, which resets the no-progress guard.
        """
        if admission_state is None:
            return None
        return admission_state + (reservation_outcome,)

    @staticmethod
    def plan_unsatisfiable_rejections(
        selection,
        per_node_host_total: Sequence[int],
        required_pages: Dict[str, int],
    ) -> Tuple[UnsatisfiablePrefillItem, ...]:
        """Pure plan: identify QUEUEING candidates larger than their node's whole pool.

        EVICTED candidates are deliberately excluded: a sequence that fitted once
        and no longer does is an engine invariant violation, not a bad request.
        """
        impossible: List[UnsatisfiablePrefillItem] = []
        for candidate in selection.candidates:
            if candidate.is_evicted:
                continue
            total = int(per_node_host_total[candidate.node_id])
            if total < 0:
                continue
            needed = int(required_pages[candidate.uuid])
            if needed > total:
                impossible.append(
                    UnsatisfiablePrefillItem(
                        uuid=candidate.uuid,
                        needed_pages=needed,
                        pool_total_pages=total,
                    )
                )
        return tuple(impossible)

    @staticmethod
    def apply_unsatisfiable_rejections(
        ctx,
        plan: Tuple[UnsatisfiablePrefillItem, ...],
        *,
        query_book,
        response_queue,
        rank_ctx: Optional[Any] = None,
        pool: Optional[Any] = None,
        seq_table: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        decode_state: Optional[Any] = None,
        model_context_length: Optional[int] = None,
        publish_capacity: Optional[Callable[[], None]] = None,
        release_slot: Optional[Callable] = None,
    ) -> List[str]:
        """Apply planned unsatisfiable-prefill rejections on this rank."""
        if not plan:
            return []
        if release_slot is None:
            from batchgen.worker.state.query_slots import release_query_book_slot as release_slot

        rank = rank_ctx.rank if rank_ctx is not None else ctx.facts.rank
        resolved_pool = pool if pool is not None else ctx.sched.pool
        traj = traj_store if traj_store is not None else ctx.sched.trajectories
        resolved_table = seq_table if seq_table is not None else ctx.sched.seq_table
        rejected: List[str] = []
        for item in plan:
            uuid = item.uuid
            needed = item.needed_pages
            total = item.pool_total_pages
            seq = resolved_pool.get_sequence(uuid)
            if seq is None:
                continue
            rejected.append(uuid)
            if rank == 0:
                logging.error(
                    "[PREFILL] Rejecting %s: initial Host KV reservation %s pages "
                    "exceeds the whole node pool (total=%s)",
                    uuid[:8], needed, total,
                )
            if (
                traj.trajectory_book is not None
                and traj.trajectory_book.has_sequence(uuid)
            ):
                traj.trajectory_book.release(traj.trajectory_book.slot_for(uuid))
                seq.release_buffer_slot()
            release_slot(
                uuid,
                query_book=query_book,
                table=resolved_table,
            )
            if rank == 0 and response_queue is not None:
                response_queue.put({
                    "type": "completion",
                    "request_id": uuid,
                    "batch_id": getattr(seq, "batch_id", None),
                    "error": {
                        "code": "host_kv_capacity_exceeded",
                        "message": (
                            f"Prompt needs {needed} Host KV pages, more than the "
                            f"whole node pool ({total} pages)"
                        ),
                    },
                    "text": "",
                })
            resolved_pool.remove_sequence(uuid)
        if publish_capacity is not None:
            publish_capacity()
        elif model_context_length is not None and hasattr(traj, "publish_pool_capacity"):
            traj.publish_pool_capacity(
                response_queue=response_queue,
                rank=rank,
                model_context_length=model_context_length,
            )
        if rejected and decode_state is not None:
            decode_state.discard_logprob_histories(rejected)
        return rejected

    @staticmethod
    def reject_unsatisfiable_requests(
        ctx,
        selection,
        per_node_host_total: Sequence[int],
        required_pages: Dict[str, int],
        *,
        query_book,
        response_queue,
        rank_ctx: Optional[Any] = None,
        pool: Optional[Any] = None,
        seq_table: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        decode_state: Optional[Any] = None,
        model_context_length: Optional[int] = None,
        publish_capacity: Optional[Callable[[], None]] = None,
    ) -> List[str]:
        """Plan and apply unsatisfiable-prefill rejections from owners or context."""
        plan = PrefillPolicy.plan_unsatisfiable_rejections(
            selection, per_node_host_total, required_pages
        )
        return PrefillPolicy.apply_unsatisfiable_rejections(
            ctx,
            plan,
            query_book=query_book,
            response_queue=response_queue,
            rank_ctx=rank_ctx,
            pool=pool,
            seq_table=seq_table,
            traj_store=traj_store,
            decode_state=decode_state,
            model_context_length=model_context_length,
            publish_capacity=publish_capacity,
        )

    @staticmethod
    def reserve_host_kv(
        ctx,
        prefill_uuids: List[str],
        *,
        host_view: Optional[Any] = None,
        prefill_state: Optional[Any] = None,
        kv_state: Optional[Any] = None,
        prefix_reuse: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        kv_engine: Optional[Any] = None,
        decode_ctx: Optional[Any] = None,
        rank_ctx: Optional[Any] = None,
        core_engine: Optional[Any] = None,
        parallel_manager: Optional[Any] = None,
        model_context_length: Optional[int] = None,
        debug_values: Optional[Any] = None,
        huggingface_ckpt_name: str = "",
        pool_enabled: Any = False,
        plan_prefill_pool_wave: Optional[Callable[..., object]] = None,
        token_cap: Optional[int] = None,
        attn_group_size: Optional[int] = None,
        replace_prefix_lookup_hits: Optional[Callable[[list, dict, List[int]], None]] = None,
        settle_trajectory_restore_plan: Optional[Callable[[list, dict, str], None]] = None,
        pool_segment_pages_provider: Optional[Callable[[], int]] = None,
        pool_wave_getter: Optional[Callable[[], object]] = None,
        prefix_cache_coordinator: Optional[Any] = None,
        attach_prefix_cache: Optional[Callable[[List[str]], None]] = None,
        build_reservation_plan: Optional[
            Callable[[List[str]], Tuple[Dict[str, Tuple[int, int]], List[Tuple[str, int]]]]
        ] = None,
        collective_capacity_ok: Optional[Callable[..., Tuple[bool, Optional[object]]]] = None,
        retry_capacity_after_reclaim: Optional[Callable[[List[Tuple[str, int]], object], bool]] = None,
        suspend_shared_prefix_credit: Optional[Callable[[str], None]] = None,
        release_prefix_attachments: Optional[Callable[[List[int]], None]] = None,
        host_views_by_group: Optional[Callable[[], dict]] = None,
        allocate_pool_host_pages: Optional[Callable[[dict, dict], None]] = None,
        reserve_kda_records: Optional[Callable[[List[str]], None]] = None,
        rollback_kda_record_reservations: Optional[Callable[[List[int]], None]] = None,
        kda_record_pages_per_sequence: Optional[Callable[[], int]] = None,
        prefill_group_pool_budgets: Optional[Callable[[], dict]] = None,
    ) -> PrefillReservationOutcome:
        """Atomically reserve Host-KV pages before ``IN_PREFILL`` is published."""
        resolved_rank_ctx = (
            rank_ctx if rank_ctx is not None else getattr(ctx.facts, "rank_ctx", None)
        )
        rank = resolved_rank_ctx.rank if rank_ctx is not None else ctx.facts.rank
        world_size = (
            resolved_rank_ctx.world_size if rank_ctx is not None else ctx.facts.world_size
        )
        device = ctx.facts.device
        enable_prefix_cache = ctx.facts.enable_prefix_cache
        pool = ctx.sched.pool
        prefix = prefix_reuse if prefix_reuse is not None else ctx.prefix
        traj = traj_store if traj_store is not None else ctx.sched.trajectories
        resolved_decode_ctx = decode_ctx if decode_ctx is not None else ctx

        resolved_host_view = host_view
        if resolved_host_view is None and kv_state is not None:
            resolved_host_view = kv_state.host_paged_kv_worker_view
        if resolved_host_view is None and core_engine is not None:
            resolved_host_view = getattr(core_engine, "host_paged_kv_worker_view", None)

        resolved_coordinator = (
            prefix_cache_coordinator
            if prefix_cache_coordinator is not None
            else getattr(prefix, "prefix_cache_coordinator", None)
        )

        def _current_pool_wave():
            if pool_wave_getter is not None:
                return pool_wave_getter()
            if prefill_state is not None:
                return prefill_state.pool_wave
            return None

        def _current_pool_waves():
            if prefill_state is not None:
                group_waves = getattr(prefill_state, "pool_group_waves", None)
                if group_waves:
                    return tuple(group_waves.values())
            wave = _current_pool_wave()
            return () if wave is None else (wave,)

        def _kda_pages_per_seq() -> int:
            if kda_record_pages_per_sequence is not None:
                return int(kda_record_pages_per_sequence())
            if traj is not None and hasattr(traj, "kda_record_pages_per_sequence"):
                return int(
                    traj.kda_record_pages_per_sequence(
                        rank_ctx=resolved_rank_ctx,
                        kv_state=kv_state,
                        prefix_reuse=prefix,
                        model_context_length=model_context_length,
                        core_engine=core_engine,
                        parallel_manager=parallel_manager,
                    )
                )
            return 0

        def _pool_seg_pages(owner_reqs) -> int:
            if not owner_reqs:
                return 0
            if pool_segment_pages_provider is not None:
                return int(pool_segment_pages_provider())
            return 0

        def _host_views() -> dict:
            if host_views_by_group is not None:
                return host_views_by_group()
            if kv_engine is not None:
                return kv_engine._host_views_by_group(resolved_decode_ctx)
            if traj is not None and kv_state is not None:
                return traj.host_views_by_group(
                    kv_state=kv_state,
                    prefix_reuse=prefix,
                    core_engine=core_engine,
                )
            return {0: resolved_host_view}

        def _suspend_credit(reason: str) -> None:
            if suspend_shared_prefix_credit is not None:
                suspend_shared_prefix_credit(reason)
            elif prefix is not None:
                prefix.suspend_shared_prefix_credit(reason, rank=rank)

        def _release_attachments(gids: List[int]) -> None:
            if release_prefix_attachments is not None:
                release_prefix_attachments(gids)
            elif kv_engine is not None:
                kv_engine._release_prefix_cache_attachments(resolved_decode_ctx, gids)

        if prefill_state is not None:
            prefill_state.clear_pool_wave()

        wave_global_ids = [
            seq.global_idx
            for seq in (pool.get_sequence(uuid) for uuid in prefill_uuids)
            if seq is not None
        ]
        reservations: Dict[str, Tuple[int, int]] = {}
        owner_requests: List[Tuple[str, int]] = []
        plan_error = False
        try:
            if enable_prefix_cache and resolved_coordinator is not None:
                if attach_prefix_cache is not None:
                    attach_prefix_cache(prefill_uuids)
                else:
                    def plan_wave(uuids, prefix_states, *, budget=None):
                        kwargs = dict(token_cap=token_cap, attn_group_size=attn_group_size)
                        if budget is not None:
                            kwargs["budget"] = budget
                        return plan_prefill_pool_wave(uuids, prefix_states, **kwargs)

                    prefix.attach_for_prefill(
                        prefill_uuids,
                        global_batch=pool,
                        rank_ctx=resolved_rank_ctx,
                        traj_store=traj,
                        kv_state=kv_state,
                        prefill_state=prefill_state,
                        core_engine=core_engine,
                        debug_values=debug_values,
                        huggingface_ckpt_name=huggingface_ckpt_name,
                        pool_enabled=pool_enabled,
                        plan_prefill_pool_wave=(
                            plan_wave if plan_prefill_pool_wave is not None and token_cap is not None
                            else plan_prefill_pool_wave
                        ),
                        replace_prefix_lookup_hits=replace_prefix_lookup_hits,
                        settle_trajectory_restore_plan=settle_trajectory_restore_plan,
                        prefill_group_pool_budgets=prefill_group_pool_budgets,
                    )
            if build_reservation_plan is not None:
                reservations, owner_requests = build_reservation_plan(prefill_uuids)
            else:
                reservations, owner_requests = kv_engine._prefill_host_reservation_plan(
                    resolved_decode_ctx,
                    prefill_uuids,
                    _owns_host_kv=resolved_rank_ctx.owns_host_kv,
                )
        except Exception:
            # Every rank must still reach the capacity collective below, or the
            # peers wait in all_gather forever while this rank raises.
            plan_error = True
            logging.exception(
                "Rank %s: prefix lookup or reservation plan failed before the "
                "host-KV capacity collective",
                rank,
            )
        if collective_capacity_ok is not None:
            capacity_ok, capacity_rows = collective_capacity_ok(
                owner_requests, local_error=plan_error
            )
        else:
            capacity_ok, capacity_rows = kv_engine._collective_prefill_host_capacity_ok(
                resolved_decode_ctx,
                owner_requests,
                plan_error,
                kda_record_pages_per_sequence=_kda_pages_per_seq(),
                pool_segment_pages=_pool_seg_pages(owner_requests),
            )
        if plan_error:
            _release_attachments(wave_global_ids)
            if prefill_state is not None:
                prefill_state.clear_pool_wave()
            raise RuntimeError(
                f"Rank {rank}: host-KV prefill plan failed; the wave was "
                "rejected collectively before any allocator mutation"
            )
        if (
            not capacity_ok and capacity_rows is not None
            and enable_prefix_cache
        ):
            # Selection sized this wave against free PLUS reclaimable pages, so
            # a shortfall here is the part of the budget still retained rather
            # than free. Release it once and re-decide on the rank-uniform pair.
            if retry_capacity_after_reclaim is not None:
                capacity_ok = retry_capacity_after_reclaim(
                    owner_requests, capacity_rows
                )
            else:
                capacity_ok = kv_engine._retry_prefill_host_capacity_after_reclaim(
                    resolved_decode_ctx,
                    owner_requests,
                    capacity_rows,
                    kda_record_pages_per_sequence=_kda_pages_per_seq(),
                    pool_segment_pages=_pool_seg_pages(owner_requests),
                )
        if not capacity_ok:
            _suspend_credit("rejected_by_capacity_snapshot")
            if rank == 0:
                logging.warning(
                    "[PREFILL] Host KV admission rejected by fresh capacity snapshot; "
                    "leaving candidates queueing/evicted"
                )
            _release_attachments(wave_global_ids)
            if prefill_state is not None:
                prefill_state.clear_pool_wave()
                prefill_state.update_admission_state(
                    reservation_outcome="rejected_by_capacity_snapshot"
                )
            return PrefillReservationOutcome(
                committed=False,
                reservation_outcome="rejected_by_capacity_snapshot",
                clear_pool_wave=True,
            )

        global_ids = [
            pool.get_sequence(uuid).global_idx
            for uuid, _ in owner_requests
        ]
        allocation_requests = [
            (pool.get_sequence(uuid).global_idx, tokens)
            for uuid, tokens in owner_requests
            if int(tokens) > 0
        ]
        local_success = True
        registered = bool(owner_requests)
        try:
            if owner_requests:
                resolved_host_view.register_sequences(global_ids)
                if _current_pool_waves() and allocate_pool_host_pages is not None:
                    allocate_pool_host_pages(
                        _host_views(),
                        {
                            pool.get_sequence(uuid).global_idx:
                            prefix.prefix_sequence_states[
                                pool.get_sequence(uuid).global_idx
                            ]
                            for uuid, _ in owner_requests
                            if pool.get_sequence(uuid).global_idx
                            in prefix.prefix_sequence_states
                        },
                    )
                if enable_prefix_cache:
                    host_views = _host_views()
                    for uuid, _ in owner_requests:
                        seq = pool.get_sequence(uuid)
                        state = prefix.prefix_sequence_states.get(seq.global_idx)
                        if state is None:
                            continue
                        for group_id, view in sorted(host_views.items()):
                            shared = state.shared_page_ids_for_group(group_id)
                            if shared:
                                view.attach_shared_prefix_pages(
                                    seq.global_idx, list(shared)
                                )
                if allocation_requests:
                    resolved_host_view.allocate_pages_for_sequences(allocation_requests)
                owner_uuids = [uuid for uuid, _ in owner_requests]
                if reserve_kda_records is not None:
                    reserve_kda_records(owner_uuids)
                elif traj is not None and hasattr(traj, "reserve_kda_records"):
                    traj.reserve_kda_records(
                        owner_uuids,
                        global_batch=pool,
                        rank_ctx=resolved_rank_ctx,
                        kv_state=kv_state,
                        prefix_reuse=prefix,
                        model_context_length=model_context_length,
                        core_engine=core_engine,
                        parallel_manager=parallel_manager,
                    )
        except Exception:
            local_success = False
            logging.exception(
                "Rank %s: host-KV prefill allocation failed after collective preflight",
                rank,
            )

        if world_size > 1:
            allocation = torch.tensor(
                [1 if local_success else 0],
                dtype=torch.int32,
                device=device,
            )
            dist.all_reduce(allocation, op=dist.ReduceOp.MIN)
            all_success = bool(int(allocation.item()))
        else:
            all_success = local_success

        if not all_success:
            if registered:
                try:
                    resolved_host_view.release_sequence_pages(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback host-KV prefill pages",
                        rank,
                    )
                try:
                    resolved_host_view.unregister_sequences(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback host-KV prefill registrations",
                        rank,
                    )
                try:
                    if rollback_kda_record_reservations is not None:
                        rollback_kda_record_reservations(global_ids)
                    elif traj is not None and hasattr(traj, "rollback_kda_record_reservations"):
                        traj.rollback_kda_record_reservations(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback KDA record reservations",
                        rank,
                    )
            for wave in _current_pool_waves():
                for sid in prefix.drop_wave_refs(
                    wave.global_ids, wave.segment_sids.values()
                ):
                    try:
                        resolved_host_view.release_sequence_pages([sid])
                    except Exception:
                        logging.exception("Rank %s: pool rollback failed for sid %s", rank, sid)
                    try:
                        resolved_host_view.unregister_sequences([sid])
                    except Exception:
                        logging.exception("Rank %s: pool unregister failed for sid %s", rank, sid)
            _release_attachments(wave_global_ids)
            _suspend_credit("rolled_back_after_allocator_failure")
            if prefill_state is not None:
                prefill_state.clear_pool_wave()
                prefill_state.update_admission_state(
                    reservation_outcome="rolled_back_after_allocator_failure"
                )
            return PrefillReservationOutcome(
                committed=False,
                reservation_outcome="rolled_back_after_allocator_failure",
                clear_pool_wave=True,
            )

        kda_record_pages = _kda_pages_per_seq()
        for uuid, (pages, tokens) in reservations.items():
            seq = pool.get_sequence(uuid)
            seq.commit_host_reservation(
                pages, tokens, pages, kda_record_pages=kda_record_pages
            )
            state = (
                prefix.prefix_sequence_states.get(seq.global_idx)
                if enable_prefix_cache
                else None
            )
            attached_pages = (
                state.attached_tokens // seq.PAGE_SIZE if state is not None else 0
            )
            seq.share_owned_pages(
                attached_pages, where="prefill reservation commit"
            )
        prefix.resume_shared_prefix_credit()
        if prefill_state is not None:
            prefill_state.update_admission_state(reservation_outcome="committed")
        return PrefillReservationOutcome(
            committed=True,
            reservation_outcome="committed",
            clear_pool_wave=False,
        )
