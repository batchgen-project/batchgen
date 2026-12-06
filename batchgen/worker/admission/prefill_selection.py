"""Prefill admission policy: selection snapshot, guard state, rejection, and reservation.

This module owns the prefill-admission policy seam behind ``PrefillPolicy`` and
its pure helper functions:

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
        "batchgen.decode_dp_group",
        "batchgen.query_book",
        "batchgen.sequence",
        "batchgen.worker.prefill",
    ),
    "reads": (
        "ctx.facts",
        "ctx.prefix",
        "ctx.prefix.drop_wave_refs",
        "ctx.prefix.prefix_sequence_states",
        "ctx.prefix.resume_shared_prefix_credit",
        "ctx.sched",
        "ctx.sched.pool.get_sequence",
        "ctx.sched.pool.get_sequence().PAGE_SIZE",
        "ctx.sched.pool.get_sequence().assigned_rank",
        "ctx.sched.pool.get_sequence().commit_host_reservation",
        "ctx.sched.pool.get_sequence().decode_dp_group",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().kv_token_budget",
        "ctx.sched.pool.get_sequence().prompt_length",
        "ctx.sched.pool.get_sequence().release_buffer_slot",
        "ctx.sched.pool.get_sequence().share_owned_pages",
        "ctx.sched.pool.get_sequence().status",
        "ctx.sched.pool.remove_sequence",
        "ctx.sched.trajectories.trajectory_book",
        "host_view.allocate_pages_for_sequences",
        "host_view.register_sequences",
        "host_view.release_sequence_pages",
        "host_view.unregister_sequences",
        "plan[].needed_pages",
        "plan[].pool_total_pages",
        "plan[].uuid",
        "response_queue.put",
        "selection.candidates",
        "selection.candidates[].is_evicted",
        "selection.candidates[].node_id",
        "selection.candidates[].uuid",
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

from dataclasses import dataclass
import hashlib
import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from batchgen.sequence import SequenceStatus
import batchgen.sequence as _sequence_module
from batchgen.worker.prefill import (
    PrefillCandidate,
    PrefillSelectionRequest,
)


def _prefill_candidate_digest(ctx, candidate_uuids: List[str]) -> int:
    """Digest the inputs the prefill candidate snapshot is derived from.

    Covers identity and ORDER plus every field
    ``_make_prefill_selection_request`` reads, including the two that decide
    a candidate's node (``assigned_rank``, ``decode_dp_group``). Gathered by
    the admission collective so a divergence is named instead of letting one
    rank reclaim, raise, or enter a collective the others do not.
    """
    hasher = hashlib.blake2b(digest_size=7)
    for uuid in candidate_uuids:
        seq = ctx.sched.pool.get_sequence(uuid)
        hasher.update(
            f"{uuid}:{int(seq.status)}:{seq.global_idx}:{seq.prompt_length}:"
            f"{seq.kv_token_budget}:{seq.PAGE_SIZE}:{seq.assigned_rank}:"
            f"{seq.decode_dp_group}:"
            f"{getattr(seq, 'prefill_order', None)};".encode()
        )
    return int.from_bytes(hasher.digest(), "little")


def _make_prefill_selection_request(
    ctx, all_candidates: List[str],
    shared_segments: Dict[str, Tuple[Tuple[int, int], ...]],
    per_node_host_free: List[int],
    num_nodes: int, chunk_size: int, *,
    per_rank_sequence_free=None, per_node_sequence_free=None,
    per_node_host_reclaimable=None,
    kda_record_pages: int = 0,
) -> PrefillSelectionRequest:
    """Snapshot the candidate metadata `select_prefill_batch` consumes."""
    ctx.prefix.note_wave_credit(bool(shared_segments))
    candidates = []
    for uuid in all_candidates:
        seq = ctx.sched.pool.get_sequence(uuid)
        seq_node = ctx.facts.rank_ctx.node_of(seq.assigned_rank)
        G = ctx.facts.attn_tp_size
        if G > 1:
            if seq.decode_dp_group is None:
                raise RuntimeError(
                    f"sequence {uuid[:8]} has no decode_dp_group before "
                    "TP prefill selection"
                )
            from batchgen.decode_dp_group import host_kv_owner_rank
            seq_node = ctx.facts.rank_ctx.node_of(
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
        ))
    return PrefillSelectionRequest(
        candidates=tuple(candidates),
        per_node_host_free=tuple(per_node_host_free),
        chunk_size=chunk_size,
        num_nodes=num_nodes,
        gpus_per_node=ctx.facts.local_world_size,
        initial_gpu_page_buffer=_sequence_module.INITIAL_GPU_PAGE_BUFFER,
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
        # 方案甲: each admitted sequence also reserves its KDA record pages
        # in the combined host budget. A VALUE the delegator resolved (the
        # record store is worker state), like the shared segments above.
        kda_record_pages=int(kda_record_pages),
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
        publish_capacity: Callable[[], None],
        release_slot: Optional[Callable] = None,
    ) -> List[str]:
        """Apply planned unsatisfiable-prefill rejections on this rank."""
        if not plan:
            return []
        if release_slot is None:
            from batchgen.query_book import release_query_book_slot as release_slot

        rank = ctx.facts.rank
        pool = ctx.sched.pool
        traj = ctx.sched.trajectories
        seq_table = ctx.sched.seq_table
        rejected: List[str] = []
        for item in plan:
            uuid = item.uuid
            needed = item.needed_pages
            total = item.pool_total_pages
            seq = pool.get_sequence(uuid)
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
                table=seq_table,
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
            pool.remove_sequence(uuid)
        publish_capacity()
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
        publish_capacity: Callable[[], None],
    ) -> List[str]:
        """Plan and apply unsatisfiable-prefill rejections from ``PrefillPhaseContext``."""
        plan = PrefillPolicy.plan_unsatisfiable_rejections(
            selection, per_node_host_total, required_pages
        )
        return PrefillPolicy.apply_unsatisfiable_rejections(
            ctx,
            plan,
            query_book=query_book,
            response_queue=response_queue,
            publish_capacity=publish_capacity,
        )

    @staticmethod
    def reserve_host_kv(
        ctx,
        prefill_uuids: List[str],
        *,
        host_view,
        pool_wave_getter: Callable[[], object],
        prefix_cache_coordinator,
        attach_prefix_cache: Callable[[List[str]], None],
        build_reservation_plan: Callable[
            [List[str]], Tuple[Dict[str, Tuple[int, int]], List[Tuple[str, int]]]
        ],
        collective_capacity_ok: Callable[..., Tuple[bool, Optional[object]]],
        retry_capacity_after_reclaim: Callable[[List[Tuple[str, int]], object], bool],
        suspend_shared_prefix_credit: Callable[[str], None],
        release_prefix_attachments: Callable[[List[int]], None],
        host_views_by_group: Callable[[], dict],
        allocate_pool_host_pages: Callable[[dict, dict], None],
        reserve_kda_records: Callable[[List[str]], None],
        rollback_kda_record_reservations: Callable[[List[int]], None],
        kda_record_pages_per_sequence: Callable[[], int],
    ) -> PrefillReservationOutcome:
        """Atomically reserve Host-KV pages before ``IN_PREFILL`` is published."""
        rank = ctx.facts.rank
        world_size = ctx.facts.world_size
        device = ctx.facts.device
        enable_prefix_cache = ctx.facts.enable_prefix_cache
        pool = ctx.sched.pool
        prefix = ctx.prefix

        wave_global_ids = [
            seq.global_idx
            for seq in (pool.get_sequence(uuid) for uuid in prefill_uuids)
            if seq is not None
        ]
        reservations: Dict[str, Tuple[int, int]] = {}
        owner_requests: List[Tuple[str, int]] = []
        plan_error = False
        try:
            if enable_prefix_cache and prefix_cache_coordinator is not None:
                attach_prefix_cache(prefill_uuids)
            reservations, owner_requests = build_reservation_plan(prefill_uuids)
        except Exception:
            # Every rank must still reach the capacity collective below, or the
            # peers wait in all_gather forever while this rank raises.
            plan_error = True
            logging.exception(
                "Rank %s: prefix lookup or reservation plan failed before the "
                "host-KV capacity collective",
                rank,
            )
        capacity_ok, capacity_rows = collective_capacity_ok(
            owner_requests, local_error=plan_error
        )
        if plan_error:
            release_prefix_attachments(wave_global_ids)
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
            capacity_ok = retry_capacity_after_reclaim(
                owner_requests, capacity_rows
            )
        if not capacity_ok:
            suspend_shared_prefix_credit("rejected_by_capacity_snapshot")
            if rank == 0:
                logging.warning(
                    "[PREFILL] Host KV admission rejected by fresh capacity snapshot; "
                    "leaving candidates queueing/evicted"
                )
            release_prefix_attachments(wave_global_ids)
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
                host_view.register_sequences(global_ids)
                if pool_wave_getter() is not None:
                    allocate_pool_host_pages(
                        host_views_by_group(),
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
                    host_views = host_views_by_group()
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
                    host_view.allocate_pages_for_sequences(allocation_requests)
                reserve_kda_records([uuid for uuid, _ in owner_requests])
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
                    host_view.release_sequence_pages(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback host-KV prefill pages",
                        rank,
                    )
                try:
                    host_view.unregister_sequences(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback host-KV prefill registrations",
                        rank,
                    )
                try:
                    rollback_kda_record_reservations(global_ids)
                except Exception:
                    logging.exception(
                        "Rank %s: failed to rollback KDA record reservations",
                        rank,
                    )
            wave = pool_wave_getter()
            if wave is not None:
                for sid in prefix.drop_wave_refs(
                    wave.global_ids, wave.segment_sids.values()
                ):
                    try:
                        host_view.release_sequence_pages([sid])
                    except Exception:
                        pass
                    try:
                        host_view.unregister_sequences([sid])
                    except Exception:
                        pass
            release_prefix_attachments(wave_global_ids)
            suspend_shared_prefix_credit("rolled_back_after_allocator_failure")
            return PrefillReservationOutcome(
                committed=False,
                reservation_outcome="rolled_back_after_allocator_failure",
                clear_pool_wave=True,
            )

        kda_record_pages = kda_record_pages_per_sequence()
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
        return PrefillReservationOutcome(
            committed=True,
            reservation_outcome="committed",
            clear_pool_wave=False,
        )
