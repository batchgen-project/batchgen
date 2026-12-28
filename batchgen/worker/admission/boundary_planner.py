"""Responsibility: Coordinate page-boundary decisions across decode ranks.
Owns: State gathering, rank-zero planning and decision broadcast.
Depends on: Decode context, KV capacity queries and caller completion rules.
Out of scope: Applying decisions and transferring KV pages."""

from __future__ import annotations

# Declared contract, checked against this module's source by
# tests/worker/test_admission_module_contracts.py: what this module reads
# off the objects it is given, what it writes on them directly, what it
# writes on an object it reached THROUGH one of them, what it mutates in
# place, and the orderings it relies on. A change here that the source
# does not match, or a source change this does not cover, fails that test.
MODULE_CONTRACT = {
    "purpose": (
        "Plan page-boundary decode completions, spare GPU-KV reservations, host "
        "evictions, ON_HOLD transitions, and async host-to-GPU loads."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.worker.bounded_collective",
        "batchgen.sequence.lifespan",
        "batchgen.sequence",
        "batchgen.worker.boundary",
        "batchgen.worker.decode",
        "batchgen.worker.protocols",
        "batchgen.worker.sync",
    ),
    "reads": (
        "ctx.core_engine",
        "ctx.facts",
        "ctx.host_view",
        "ctx.sched",
        "ctx.sched.pool.get_sequence().assigned_rank",
        "ctx.sched.pool.get_sequence().completion_delivered",
        "ctx.sched.pool.get_sequence().current_context_length",
        "ctx.sched.pool.get_sequence().decode_dp_group",
        "ctx.sched.pool.get_sequence().decoded_length",
        "ctx.sched.pool.get_sequence().eos_reached",
        "ctx.sched.pool.get_sequence().get_additional_gpu_pages_needed",
        "ctx.sched.pool.get_sequence().get_gpu_pages_for_initial_load",
        "ctx.sched.pool.get_sequence().get_host_growth_pages",
        "ctx.sched.pool.get_sequence().get_reclaimable_gpu_pages",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().gpu_pages_allocated",
        "ctx.sched.pool.get_sequence().host_owned_pages",
        "ctx.sched.pool.get_sequence().host_pages_allocated",
        "ctx.sched.pool.get_sequence().host_token_capacity",
        "ctx.sched.pool.get_sequence().kda_record_pages",
        "ctx.sched.pool.get_sequence().kv_token_budget",
        "ctx.sched.pool.get_sequence().log_event",
        "ctx.sched.pool.get_sequence().max_decode_length",
        "ctx.sched.pool.get_sequence().mirror_decode_state",
        "ctx.sched.pool.get_sequence().mirror_host_counters",
        "ctx.sched.pool.get_sequence().mirror_prompt_length",
        "ctx.sched.pool.get_sequence().needs_host_kv_growth",
        "ctx.sched.pool.get_sequence().original_max_decode_length",
        "ctx.sched.pool.get_sequence().original_prompt_length",
        "ctx.sched.pool.get_sequence().prompt_length",
        "ctx.sched.pool.get_sequence().reentry_decoded_baseline",
        "ctx.sched.pool.get_sequence().repair_context_identity",
        "ctx.sched.pool.get_sequence().status",
        "ctx.sched.pool.get_sequence().total_decoded_before_eviction",
        "ctx.sched.pool.get_sequence().validate_metadata",
        "gpu_manager.config",
        "gpu_manager.count_exclusive_gpu_pages",
        "gpu_manager.free_page_count_fast",
        "ctx.sched.trajectories.trajectory_book.has_sequence",
        "ctx.sched.trajectories.trajectory_book.metadata",
        "gpu_manager.is_initialized",
        "kv._make_boundary_decision_request",
        "kv_engine._gather_host_kv_stats_by_node",
        "kv_engine._get_effective_chunk_size",
        "kv_state.gpu_paged_kv_cache_manager",
        "kv_state.gpu_paged_kv_cache_manager.config",
        "kv_state.gpu_paged_kv_cache_manager.free_page_count_fast",
        "kv_state.gpu_paged_kv_cache_manager.is_initialized",
        "kv_state.host_paged_kv_worker_view",
        "local_candidate_state.items",
        "local_seq_state.items",
        "seq.uuid",
        "state.get",
    ),
    "writes": (
        "timing.gather_ms",
        "timing.num_completed",
        "timing.num_onhold",
    ),
    "writes_via_local": (
        "ctx.sched.pool.get_sequence()._rep_detected",
        "ctx.sched.pool.get_sequence().eos_reached",
        "ctx.sched.pool.get_sequence().kda_record_pages",
        "ctx.sched.pool.get_sequence().max_decode_length",
        "ctx.sched.pool.get_sequence().original_max_decode_length",
        "ctx.sched.pool.get_sequence().reentry_decoded_baseline",
        "ctx.sched.pool.get_sequence().total_decoded_before_eviction",
    ),
    "mutates": (),
    "orderings": (
        "the gather precedes the decision, and the decision precedes the broadcast, because every rank must act on the same verdict.",
        "the local mirror of another rank's sequence is updated only after that rank's state has been gathered, and only for a sequence this rank does not own.",
    ),
}

import hashlib
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.sequence import SequenceStatus
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.boundary import (
    BoundaryDecisions,
    BoundaryHandler,
    validate_boundary_payload_alignment,
)
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_gather,
    bounded_all_gather_object,
    bounded_all_reduce,
    bounded_broadcast_object_list,
    make_wait_probe,
)
from batchgen.worker.decode import reduce_decode_capacity_snapshot
from batchgen.worker.protocols import KVCapacityPlannerProtocol


_BOUNDARY_GLOO_GROUP_CACHE: Dict[Tuple[int, int], object] = {}


def _get_boundary_gloo_group(world_size: int):
    """Return the shared persistent CPU Gloo group for page-boundary collectives."""
    from batchgen.worker.sync import get_cpu_control_group

    return get_cpu_control_group(world_size, dist_mod=dist)


def _digest_boundary_local_state(
    local_seq_state: dict,
    local_candidate_state: dict,
) -> bytes:
    """Fast deterministic 128-bit blake2b digest over boundary local state.

    Replaces ``pickle.dumps`` over nested sorted dicts with direct incremental
    blake2b updates covering every field of ``local_seq_state`` and
    ``local_candidate_state``.
    """
    h = hashlib.blake2b(digest_size=16)
    for uuid in sorted(local_seq_state):
        s = local_seq_state[uuid]
        h.update(b"S\x00")
        h.update(uuid.encode("utf-8"))
        h.update(
            f"\x00{s['decoded_length']},{s['current_context_length']},"
            f"{s['gpu_pages_allocated']},{int(bool(s['eos_reached']))},"
            f"{int(bool(s['rep_detected']))},{int(bool(s['completed']))},"
            f"{s['additional_pages_needed']},{s['assigned_rank']},"
            f"{s['decode_dp_group']},{int(bool(s['needs_host_growth']))},"
            f"{s['host_growth_pages']},{s['host_pages_allocated']},"
            f"{s['host_owned_pages']},{s['kda_record_pages']},"
            f"{s['host_token_capacity']},{s['prompt_length']},"
            f"{s['reentry_decoded_baseline']},{s['max_decode_length']},"
            f"{s['original_max_decode_length']},{s['trajectory_token_length']},"
            f"{s['trajectory_decoded_length']},"
            f"{s['total_decoded_before_eviction']}\n".encode("utf-8")
        )
    for uuid in sorted(local_candidate_state):
        c = local_candidate_state[uuid]
        h.update(b"C\x00")
        h.update(uuid.encode("utf-8"))
        h.update(
            f"\x00{c['pages_needed']},{c['assigned_rank']},"
            f"{c['decode_dp_group']},{c['status']},{c['decoded_length']}\n".encode("utf-8")
        )
    return h.digest()


def _digest_tp_group_state(
    local_seq_state: dict,
    local_candidate_state: dict,
) -> bytes:
    """Fast deterministic 128-bit blake2b digest for multi-group TP alignment."""
    h = hashlib.blake2b(digest_size=16)
    for uuid in sorted(local_seq_state):
        s = local_seq_state[uuid]
        h.update(b"S\x00")
        h.update(uuid.encode("utf-8"))
        h.update(
            f"\x00{s['decode_dp_group']},{s['host_owned_pages']},"
            f"{s['decoded_length']},{s['current_context_length']},"
            f"{int(bool(s['eos_reached']))},{int(bool(s['rep_detected']))},"
            f"{int(bool(s['completed']))}\n".encode("utf-8")
        )
    for uuid in sorted(local_candidate_state):
        c = local_candidate_state[uuid]
        h.update(b"C\x00")
        h.update(uuid.encode("utf-8"))
        h.update(
            f"\x00{c['decode_dp_group']},{c['status']},"
            f"{c['pages_needed']},{c['decoded_length']}\n".encode("utf-8")
        )
    return h.digest()


def _validate_pure_tp_local_payload(
    decode_uuids: List[str],
    local_seq_state: dict,
    local_candidate_state: dict,
    per_rank_totals: List[int],
    per_rank_frees: List[int],
) -> None:
    """Single-pass equivalent of ``validate_boundary_payload_alignment`` for
    pure TP (``attn_tp_size == world_size``) when all ranks matched a 124-bit
    digest over ``local_seq_state`` and ``local_candidate_state``."""
    errors: List[str] = []
    decode_uuids_set = set(decode_uuids)

    missing_active = [u for u in decode_uuids if u not in local_seq_state]
    if missing_active:
        errors.append(
            "decode UUIDs missing from gathered seq_state: "
            f"count={len(missing_active)} first={missing_active[:8]}"
        )
    unexpected_active = [u for u in local_seq_state if u not in decode_uuids_set]
    if unexpected_active:
        errors.append(
            "gathered active UUIDs are absent from decode list: "
            f"count={len(unexpected_active)} first={unexpected_active[:8]}"
        )
    active_wrong_owner = [
        (u, s.get("decode_dp_group") if isinstance(s, dict) else None)
        for u, s in local_seq_state.items()
        if not (isinstance(s, dict) and isinstance(s.get("decode_dp_group"), int) and s.get("decode_dp_group") == 0)
    ]
    if active_wrong_owner:
        errors.append(
            "active UUID owner/rank mismatch: "
            + ", ".join(
                f"{u}(reported_rank=0, group={g})"
                for u, g in active_wrong_owner[:8]
            )
        )

    active_candidate_overlap = [u for u in decode_uuids if u in local_candidate_state]
    if active_candidate_overlap:
        errors.append(
            "decode UUIDs also reported as load candidates: "
            f"count={len(active_candidate_overlap)} first={active_candidate_overlap[:8]}"
        )
    candidate_wrong_owner = []
    candidate_bad_status = []
    for u, c in local_candidate_state.items():
        group = c.get("decode_dp_group") if isinstance(c, dict) else None
        if not isinstance(group, int) or group != 0:
            candidate_wrong_owner.append((u, group))
        status = c.get("status") if isinstance(c, dict) else None
        if status not in (None, "PREFILLED", "ON_HOLD"):
            candidate_bad_status.append((u, status))
    if candidate_wrong_owner:
        errors.append(
            "candidate UUID owner/rank mismatch: "
            + ", ".join(
                f"{u}(reported_rank=0, group={g})"
                for u, g in candidate_wrong_owner[:8]
            )
        )
    if candidate_bad_status:
        errors.append(
            "load candidates have invalid status: "
            + ", ".join(
                f"{u}(rank=0, status={status})"
                for u, status in candidate_bad_status[:8]
            )
        )
    if any(total < 0 for total in per_rank_totals):
        errors.append(f"boundary payload has negative total_pages: {per_rank_totals}")
    if any(free < 0 for free in per_rank_frees):
        errors.append(f"boundary payload has negative free_pages: {per_rank_frees}")
    if any(free > total for free, total in zip(per_rank_frees, per_rank_totals)):
        errors.append(
            "boundary payload free_pages exceed total_pages: "
            f"totals={per_rank_totals}, free={per_rank_frees}"
        )
    if len(set(per_rank_totals)) != 1:
        errors.append(
            "boundary payload total page count diverged across ranks: "
            f"{per_rank_totals}"
        )
    if errors:
        raise RuntimeError(
            "[SCHED_INVARIANT] boundary gather misalignment: " + " | ".join(errors)
        )


def _trajectory_slot(ctx, seq) -> int:
    if ctx.sched.trajectories.trajectory_book is None:
        raise RuntimeError(f"sequence {seq.uuid} has no active trajectory slot")
    try:
        # Slot numbers are local to a node's allocator, so the same UUID holds
        # different slots on different nodes; never trust the process-global
        # ``_buffer_slot`` field (last set on another node) as the lookup key.
        return ctx.sched.trajectories.slot_for(seq.uuid)
    except KeyError as exc:
        raise RuntimeError(
            f"sequence {seq.uuid} has no active trajectory reservation"
        ) from exc


def _sync_trajectory_metadata(ctx, seq, state) -> None:
    """Refresh a local QueryBook mirror from the owning rank's lengths."""
    if not ctx.sched.trajectories.has_sequence(seq.uuid):
        return
    token_length = state.get("trajectory_token_length")
    if token_length is None:
        return
    ctx.sched.trajectories.synchronize_metadata(
        _trajectory_slot(ctx, seq),
        prompt_length=int(state["prompt_length"]),
        token_length=int(token_length),
        decoded_length=int(
            state.get("trajectory_decoded_length", state["decoded_length"])
        ),
    )


def _compute_decisions(
    ctx, kv, max_rank_bsz, decode_uuids, global_seq_state, global_candidate_info,
    per_rank_free, per_rank_total, chunk_size, per_node_host_stats,
    per_rank_free_state_slots: Tuple[int, ...] = (),
):
    """The rank-0 decision: build the frozen request, run the pure planner."""
    return BoundaryHandler.compute_decisions(
        kv._make_boundary_decision_request(
            ctx, decode_uuids, global_seq_state, global_candidate_info,
            per_rank_free, per_rank_total, chunk_size, per_node_host_stats,
            max_rank_bsz,
            per_rank_free_state_slots=per_rank_free_state_slots,
        )
    )


class BoundaryPlanner:
    """Stateless: everything it touches comes in through ``plan``."""

    def plan(
        self,
        ctx,
        is_sequence_completed: Callable,
        max_rank_bsz: Optional[int],
        decode_uuids: List[str],
        gpu_manager,
        timing,
        t0: float,
        *,
        deadline_check=None,
        shutdown_probe=None,
        kv_engine: Optional[KVCapacityPlannerProtocol] = None,
        phase_runtime: Optional[Any] = None,
        kv_state: Optional[Any] = None,
    ):
        """Gather, decide on rank 0, broadcast.

        Returns ``(decisions, global_seq_state, worker_view, chunk_size, t0)``:
        the decisions every rank now holds, the merged per-sequence state the
        carry-out reads, the host view the decision was computed against, the
        effective host chunk size, and the timer mark for the next section.
        """
        probe = make_wait_probe(
            "boundary planning", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if probe is not None else {}
        if kv_engine is None:
            raise ValueError("BoundaryPlanner.plan requires kv_engine")
        kv = kv_engine
        resolved_max_rank_bsz = (
            int(max_rank_bsz)
            if max_rank_bsz is not None
            else int(getattr(phase_runtime, "decode_padding_bsz", 0) or 0)
        )
        resolved_gpu = gpu_manager
        if resolved_gpu is None and kv_state is not None:
            resolved_gpu = kv_state.gpu_paged_kv_cache_manager
        if resolved_gpu is None:
            resolved_gpu = getattr(ctx, "gpu_kv", None)
        # ========== PHASE 1: SINGLE BATCHED ALL_GATHER ==========
        t0 = time.perf_counter()

        local_payload_error = None
        try:
            if resolved_gpu is not None and resolved_gpu.is_initialized:
                local_free_pages = resolved_gpu.free_page_count_fast()
                local_total_pages = resolved_gpu.config.num_pages
            else:
                local_free_pages = 0
                local_total_pages = 0
        except Exception as exc:
            # Carry allocator stats failures through the payload gather so
            # peers do not block while this rank raises before all-gather.
            local_free_pages = 0
            local_total_pages = 0
            local_payload_error = (
                f"GPU-KV stats: {type(exc).__name__}: {exc}"
            )

        try:
            kda_mgr_fn = getattr(ctx.sched.trajectories, "kda_state_manager", None)
            kda_manager = kda_mgr_fn() if callable(kda_mgr_fn) else None
            local_free_state_slots = (
                int(kda_manager.get_stats().num_free_state_items)
                if kda_manager is not None
                else -1
            )
        except Exception as exc:
            local_free_state_slots = -1
            if local_payload_error is None:
                local_payload_error = (
                    f"KDA-state stats: {type(exc).__name__}: {exc}"
                )

        # DEBUG: Log decode_uuids and which ones this rank owns
        my_owned = [u for u in decode_uuids if u in ctx.sched.seq_table.uuid_to_local]
        if ctx.facts.rank == 0:
            logging.debug(
                f"Rank {ctx.facts.rank}: State gathering - decode_uuids_len={len(decode_uuids)}, "
                f"my_owned_count={len(my_owned)}"
            )

        # Build local state for sequences owned by this rank
        try:
            chunk_size = kv._get_effective_chunk_size(ctx)
        except Exception as exc:
            chunk_size = 0
            local_payload_error = (
                f"chunk size: {type(exc).__name__}: {exc}"
            )
        local_seq_state = {}
        traj_book = ctx.sched.trajectories.trajectory_book
        for uuid in decode_uuids:
            if uuid in ctx.sched.seq_table.uuid_to_local:
                seq = ctx.sched.pool.get_sequence(uuid)
                try:
                    is_completed = is_sequence_completed(seq)
                    seq.validate_metadata(
                        f"rank {ctx.facts.rank} _page_boundary_fast/decode_state",
                        allow_terminal_capacity_gap=is_completed,
                    )
                    exclusive_pages = gpu_manager.count_exclusive_gpu_pages(seq.global_idx)
                    # The boundary fence retired every readback. StepScheduler
                    # uses this same demand with already-projected vanilla
                    # counters, or retired variable-width counts, before voting.
                    additional_pages = seq.get_additional_gpu_pages_needed(
                        max_step_tokens=ctx.facts.max_step_tokens,
                        crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                    )
                    reclaimable = seq.get_reclaimable_gpu_pages(
                        max_step_tokens=ctx.facts.max_step_tokens,
                        crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                    )
                except Exception as exc:
                    local_payload_error = (
                        f"decode {uuid}: {type(exc).__name__}: {exc}"
                    )
                    continue
                if traj_book is not None and traj_book.has_sequence(uuid):
                    traj_meta = traj_book.metadata(_trajectory_slot(ctx, seq))
                    traj_token_length = traj_meta.token_length
                    traj_decoded_length = traj_meta.decoded_length
                else:
                    traj_token_length = None
                    traj_decoded_length = None
                local_seq_state[uuid] = {
                    'decoded_length': seq.decoded_length,
                    'current_context_length': seq.current_context_length,
                    'gpu_pages_allocated': seq.gpu_pages_allocated,
                    'exclusive_gpu_pages': exclusive_pages,
                    'eos_reached': seq.eos_reached,
                    'rep_detected': getattr(seq, '_rep_detected', False),
                    'completed': is_completed,
                    'completion_delivered': seq.completion_delivered,
                    'additional_pages_needed': additional_pages,
                    'reclaimable_gpu_pages': reclaimable,
                    'kv_token_budget': seq.kv_token_budget,
                    'assigned_rank': seq.assigned_rank,  # Include for consistency
                    # Option 1 (G>1): the serve-group id. The boundary validator keys
                    # group ownership on this (a uuid is reported by exactly its G
                    # contiguous ranks [g*G,(g+1)*G)), not on a single assigned_rank.
                    'decode_dp_group': seq.decode_dp_group,
                    # Host KV growth fields
                    'needs_host_growth': seq.needs_host_kv_growth(
                        chunk_size,
                        max_step_tokens=ctx.facts.max_step_tokens,
                        crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                    ),
                    'host_growth_pages': seq.get_host_growth_pages(chunk_size),
                    'host_pages_allocated': seq.host_pages_allocated,
                    'host_owned_pages': seq.host_owned_pages,
                    # KDA state record pages in the combined host budget
                    # (表 B): joins the eviction benefit next to
                    # host_owned_pages. 0 when no per-sequence record exists.
                    'kda_record_pages': seq.kda_record_pages,
                    'host_token_capacity': seq.host_token_capacity,
                    # prompt_length: required so Phase 4.C can compute the
                    # re-entry reconstruction length on ALL ranks deterministically,
                    # not just the owner. Without this, non-owning ranks have a
                    # stale prompt_length for re-evicted sequences (where the
                    # owner has already rewritten prompt_length in a prior
                    # eviction). See Phase 4.C.
                    'prompt_length': seq.prompt_length,
                    'reentry_decoded_baseline': seq.reentry_decoded_baseline,
                    'max_decode_length': seq.max_decode_length,
                    'original_max_decode_length': seq.original_max_decode_length,
                    # QueryBook metadata is process-local even though its token
                    # pages are node-shared. Publish the owner's lengths so
                    # non-owning ranks can repair their mirror before re-entry.
                    'trajectory_token_length': traj_token_length,
                    'trajectory_decoded_length': traj_decoded_length,
                    # total_decoded_before_eviction: propagated here so the
                    # next _prepare_prefill_batch's eviction priority sort is
                    # consistent across ranks.
                    'total_decoded_before_eviction': seq.total_decoded_before_eviction,
                }

        # Get candidates for loading - report PREFILLED/ON_HOLD sequences that could be loaded
        # CRITICAL FIX: Only report PREFILLED or ON_HOLD sequences as load candidates.
        # QUEUEING sequences have NOT been registered with host KV yet (registration
        # happens during _config_prefill_for_batch), so trying to load them would fail
        # with "Sequence X is not registered" error from the host KV backend.
        decode_uuids_set = set(decode_uuids)
        local_candidate_state = {}
        valid_load_statuses = {SequenceStatus.PREFILLED, SequenceStatus.ON_HOLD}
        for uuid in ctx.sched.seq_table.uuid_to_local.keys():
            if uuid in decode_uuids_set:
                continue  # Already in decode batch
            seq = ctx.sched.pool.get_sequence(uuid)
            if seq is None:
                continue
            if seq.status == SequenceStatus.COMPLETED:
                continue  # Don't load completed sequences
            if seq.status not in valid_load_statuses:
                continue  # Only load PREFILLED/ON_HOLD (not QUEUEING/IN_PREFILL)
            try:
                seq.validate_metadata(f"rank {ctx.facts.rank} _page_boundary_fast/load_candidate")
            except Exception as exc:
                local_payload_error = (
                    f"load candidate {uuid}: {type(exc).__name__}: {exc}"
                )
                continue
            try:
                pages_needed = seq.get_gpu_pages_for_initial_load(
                    max_step_tokens=ctx.facts.max_step_tokens,
                    crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                )
            except Exception as exc:
                local_payload_error = (
                    f"load candidate {uuid} page count: {type(exc).__name__}: {exc}"
                )
                continue
            # Report this as a potential load candidate
            local_candidate_state[uuid] = {
                'pages_needed': pages_needed,
                'current_context_length': seq.current_context_length,
                'kv_token_budget': seq.kv_token_budget,
                'assigned_rank': seq.assigned_rank,
                'decode_dp_group': seq.decode_dp_group,  # Option 1 group-ownership key
                'status': seq.status.name,  # Include status for debugging
                'decoded_length': seq.decoded_length,  # For prioritized loading
            }

        # Pack everything into one dict for single all_gather.
        # When attn_tp_size > 1, all G ranks in a decode_dp_group hold identical
        # per-sequence and load-candidate metadata. Let the group leader send
        # the full payload plus a cryptographic alignment digest while followers
        # send only their allocator counts, error status, and alignment digest;
        # any digest mismatch falls back to a full all_gather_object so
        # validate_boundary_payload_alignment still sees every rank's full dict
        # and emits its exact fail-closed diagnostic.
        local_payload = {
            'free_pages': local_free_pages,
            'total_pages': local_total_pages,
            'free_state_slots': local_free_state_slots,
            'error': local_payload_error,
            'seq_state': local_seq_state,
            'candidate_state': local_candidate_state,
        }

        _G_wire = int(ctx.facts.attn_tp_size)
        _gather_dev = getattr(ctx.facts, "device", None)
        _gloo_group = _get_boundary_gloo_group(ctx.facts.world_size)
        _gloo_obj_kwargs = {"group": _gloo_group} if _gloo_group is not None else {}
        _pure_tp_gloo_ok = (
            _G_wire == ctx.facts.world_size
            and _G_wire > 1
            and _gloo_group is not None
            and callable(getattr(dist, "all_gather", None))
        )
        _pure_tp_cuda_ok = (
            probe is None
            and not _pure_tp_gloo_ok
            and _G_wire == ctx.facts.world_size
            and _G_wire > 1
            and callable(getattr(dist, "all_gather_into_tensor", None))
            and callable(getattr(dist, "is_initialized", None))
            and dist.is_initialized()
            and getattr(_gather_dev, "type", None) == "cuda"
        )
        _pure_tp_matched = False
        _pure_tp_rows = None
        all_payloads = None
        if _pure_tp_gloo_ok or _pure_tp_cuda_ok:
            _full_digest = _digest_boundary_local_state(
                local_seq_state, local_candidate_state
            )
            _mask = (1 << 62) - 1
            _d0 = int.from_bytes(_full_digest[:8], "little") & _mask
            _d1 = int.from_bytes(_full_digest[8:], "little") & _mask
            if _pure_tp_gloo_ok:
                _local_vec = torch.tensor(
                    [
                        int(local_free_pages),
                        int(local_total_pages),
                        1 if local_payload_error else 0,
                        _d0,
                        _d1,
                        int(local_free_state_slots),
                    ],
                    dtype=torch.int64,
                )
                _gathered_list = [
                    torch.zeros(6, dtype=torch.int64)
                    for _ in range(ctx.facts.world_size)
                ]
                if probe is None:
                    dist.all_gather(_gathered_list, _local_vec, group=_gloo_group)
                elif not bounded_all_gather(
                    _gathered_list, _local_vec, probe=probe, group=_gloo_group,
                ):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary planning")
                _rows = [row.tolist() for row in _gathered_list]
            else:
                _local_vec = torch.tensor(
                    [
                        int(local_free_pages),
                        int(local_total_pages),
                        1 if local_payload_error else 0,
                        _d0,
                        _d1,
                        int(local_free_state_slots),
                    ],
                    dtype=torch.int64,
                    device=_gather_dev,
                )
                _gathered_vec = torch.empty(
                    (ctx.facts.world_size, 6),
                    dtype=torch.int64,
                    device=_gather_dev,
                )
                dist.all_gather_into_tensor(_gathered_vec, _local_vec)
                _rows = _gathered_vec.tolist()
            if all(r[2] == 0 and r[3] == _d0 and r[4] == _d1 for r in _rows):
                _pure_tp_matched = True
                _pure_tp_rows = _rows
            else:
                if probe is None:
                    all_payloads = [None] * ctx.facts.world_size
                    dist.all_gather_object(all_payloads, local_payload, **_gloo_obj_kwargs)
                else:
                    completed, all_payloads = bounded_all_gather_object(
                        local_payload,
                        world_size=ctx.facts.world_size,
                        device=ctx.facts.device,
                        probe=probe,
                        group=_gloo_group,
                    )
                    if not completed:
                        raise BoundedCollectiveShutdown("cohort shutdown during boundary planning")
        elif _G_wire > 1 and ctx.facts.world_size >= _G_wire and ctx.facts.world_size % _G_wire == 0:
            _tp_digest = _digest_tp_group_state(
                local_seq_state, local_candidate_state
            )
            if ctx.facts.rank % _G_wire == 0:
                wire_payload = dict(local_payload)
                wire_payload['tp_digest'] = _tp_digest
            else:
                wire_payload = {
                    'free_pages': local_free_pages,
                    'total_pages': local_total_pages,
                    'free_state_slots': local_free_state_slots,
                    'error': local_payload_error,
                    'tp_digest': _tp_digest,
                    'compact_follower': True,
                }
            all_payloads = [None] * ctx.facts.world_size
            dist.all_gather_object(all_payloads, wire_payload, **_gloo_obj_kwargs)
            need_full_gather = False
            for rank_idx, payload in enumerate(all_payloads):
                if not isinstance(payload, dict):
                    need_full_gather = True
                    break
                if payload.get('compact_follower'):
                    leader_idx = (rank_idx // _G_wire) * _G_wire
                    leader_payload = all_payloads[leader_idx]
                    if (
                        not isinstance(leader_payload, dict)
                        or leader_payload.get('compact_follower')
                        or payload.get('tp_digest') != leader_payload.get('tp_digest')
                    ):
                        need_full_gather = True
                        break
            if need_full_gather:
                all_payloads = [None] * ctx.facts.world_size
                dist.all_gather_object(all_payloads, local_payload, **_gloo_obj_kwargs)
            else:
                for rank_idx, payload in enumerate(all_payloads):
                    if isinstance(payload, dict) and payload.get('compact_follower'):
                        leader_payload = all_payloads[(rank_idx // _G_wire) * _G_wire]
                        payload['seq_state'] = leader_payload['seq_state']
                        payload['candidate_state'] = leader_payload['candidate_state']
        else:
            all_payloads = [None] * ctx.facts.world_size
            dist.all_gather_object(all_payloads, local_payload, **_gloo_obj_kwargs)

        if _pure_tp_matched:
            per_rank_free = [int(r[0]) for r in _pure_tp_rows]
            per_rank_total = [int(r[1]) for r in _pure_tp_rows]
            _raw_state_slots = [int(r[5]) for r in _pure_tp_rows]
            _validate_pure_tp_local_payload(
                decode_uuids,
                local_seq_state,
                local_candidate_state,
                per_rank_total,
                per_rank_free,
            )
        else:
            payload_errors = [
                f"rank {rank_idx}: {payload.get('error')}"
                for rank_idx, payload in enumerate(all_payloads)
                if isinstance(payload, dict) and payload.get('error')
            ]
            if payload_errors:
                raise RuntimeError(
                    "[SCHED_INVARIANT] boundary payload validation failed: "
                    + " | ".join(payload_errors)
                )
            validate_boundary_payload_alignment(
                decode_uuids, all_payloads, group_size=ctx.facts.attn_tp_size
            )
            per_rank_free = [p['free_pages'] for p in all_payloads]
            per_rank_total = [p['total_pages'] for p in all_payloads]
            _raw_state_slots = [p.get('free_state_slots', -1) for p in all_payloads]

        timing.gather_ms = (time.perf_counter() - t0) * 1000

        # ========== PHASE 2: MERGE GATHERED DATA + RANK-0 DECISIONS ==========
        t0 = time.perf_counter()

        per_rank_free_state_slots = (
            tuple(int(v) for v in _raw_state_slots)
            if all(v is not None and int(v) >= 0 for v in _raw_state_slots)
            else ()
        )
        # Validate the live allocator snapshot on EVERY rank before rank 0
        # computes or broadcasts decisions.  Keeping this check inside the
        # rank-0 planner would strand peers in broadcast when one total differs.
        reduce_decode_capacity_snapshot(
            tuple(per_rank_total),
            tuple(per_rank_free),
            world_size=ctx.facts.world_size,
            attn_tp_size=ctx.facts.attn_tp_size,
        )

        _G_merge = ctx.facts.attn_tp_size
        if _pure_tp_matched:
            global_seq_state = {}
            for uuid, state in local_seq_state.items():
                merged = dict(state)
                merged['owning_rank'] = 0
                global_seq_state[uuid] = merged
            global_candidate_info = dict(local_candidate_state)
        else:
            global_seq_state = {}
            for rank_idx, payload in enumerate(all_payloads):
                if payload and payload['seq_state']:
                    for uuid, state in payload['seq_state'].items():
                        if _G_merge > 1:
                            _g = state.get('decode_dp_group')
                            leader_rank = _g * _G_merge if _g is not None else rank_idx
                            if rank_idx != leader_rank and uuid in global_seq_state:
                                continue
                            merged = dict(state)
                            merged['owning_rank'] = leader_rank
                            global_seq_state[uuid] = merged
                        else:
                            merged = dict(state)
                            merged['owning_rank'] = rank_idx
                            global_seq_state[uuid] = merged
            if _G_merge > 1:
                for uuid, state in global_seq_state.items():
                    if 'exclusive_gpu_pages' in state:
                        state['exclusive_gpu_pages'] = min(
                            payload['seq_state'][uuid]['exclusive_gpu_pages']
                            for payload in all_payloads
                            if payload and uuid in payload.get('seq_state', {})
                            and 'exclusive_gpu_pages' in payload['seq_state'][uuid]
                        )
            global_candidate_info = {}
            candidate_fields = (
                'pages_needed', 'current_context_length', 'kv_token_budget',
                'decode_dp_group', 'decoded_length', 'status',
            )
            for payload in all_payloads:
                if payload and payload['candidate_state']:
                    for uuid, info in payload['candidate_state'].items():
                        first = global_candidate_info.setdefault(uuid, info)
                        if first is not info and any(first.get(field) != info.get(field) for field in candidate_fields):
                            raise RuntimeError(
                                f"[SCHED_INVARIANT] load candidate {uuid} diverged across TP ranks"
                            )
        need_reclaimable = any(
            bool(state.get("needs_host_growth")) for state in global_seq_state.values()
        )

        # VALIDATION: Check that all decode_uuids have state reported
        missing_uuids = [u for u in decode_uuids if u not in global_seq_state]
        if missing_uuids:
            missing_details = []
            for missing_uuid in missing_uuids[:10]:
                seq = ctx.sched.pool.get_sequence(missing_uuid)
                expected_rank = seq.assigned_rank if seq else "N/A"
                in_local_map = missing_uuid in ctx.sched.seq_table.uuid_to_local
                seq_status = seq.status.name if seq else "NOT_FOUND"
                rank_reported = (
                    [r for r, p in enumerate(all_payloads)
                     if p and p.get('seq_state', {}).get(missing_uuid)]
                    if all_payloads is not None
                    else []
                )
                missing_details.append(
                    f"{missing_uuid}(assigned_rank={expected_rank}, in_local_map={in_local_map}, "
                    f"status={seq_status}, reported_by_ranks={rank_reported})"
                )
            raise RuntimeError(
                f"Rank {ctx.facts.rank}: [SCHED_INVARIANT] {len(missing_uuids)} active decode "
                f"UUIDs missing from gathered seq_state; decode_uuids_len={len(decode_uuids)}, "
                f"global_seq_state_len={len(global_seq_state)}, details={missing_details}"
            )

        # Update local SequenceEntry with gathered info (for sequences on other ranks).
        # Under pure-TP digest match, every active sequence is locally owned on
        # all ranks AND its QueryBook trajectory lengths matched across all
        # ranks in the digest, so neither remote mirroring nor trajectory sync
        # nor the post-gather error all_reduce is needed (collectively agreed
        # because _pure_tp_matched is derived from identical gathered rows).
        if not _pure_tp_matched:
            post_gather_errors = []
            for uuid, state in global_seq_state.items():
                is_local = uuid in ctx.sched.seq_table.uuid_to_local
                if not is_local:
                    seq = ctx.sched.pool.get_sequence(uuid)
                    if seq is not None:
                        seq.mirror_decode_state(
                            state['decoded_length'],
                            state['current_context_length'],
                            state['gpu_pages_allocated'],
                        )
                        seq.eos_reached = state['eos_reached']
                        if state.get('rep_detected', False):
                            seq._rep_detected = True
                        # Sync host KV fields to keep all ranks consistent for migration planning
                        seq.mirror_host_counters(
                            state['host_pages_allocated'],
                            state['host_owned_pages'],
                            state['host_token_capacity'],
                        )
                        seq.kda_record_pages = state['kda_record_pages']
                        # Sync prompt_length (may have been rewritten by a prior
                        # eviction on the owner) and total_decoded_before_eviction
                        # so Phase 4 mutations can be computed deterministically on
                        # all ranks, and the next _prepare_prefill_batch selection
                        # priority sort is consistent.
                        if 'prompt_length' in state:
                            seq.mirror_prompt_length(state['prompt_length'])
                        if 'reentry_decoded_baseline' in state:
                            seq.reentry_decoded_baseline = state['reentry_decoded_baseline']
                        if 'max_decode_length' in state:
                            seq.max_decode_length = state['max_decode_length']
                        if 'original_max_decode_length' in state:
                            seq.original_max_decode_length = state['original_max_decode_length']
                        if 'total_decoded_before_eviction' in state:
                            seq.total_decoded_before_eviction = state['total_decoded_before_eviction']
                        # Validate gathered ctx_len
                        expected_ctx = seq.original_prompt_length + seq.decoded_length
                        if seq.current_context_length != expected_ctx:
                            seq.log_event(SeqEvent.CTX_MISMATCH, ctx.facts.rank,
                                f"gathered_ctx={seq.current_context_length}, expected={expected_ctx}")
                            seq.repair_context_identity()
                        try:
                            seq.validate_metadata(
                                f"rank {ctx.facts.rank} _page_boundary_fast/gathered_state",
                                require_owner_tensors=False,
                                allow_terminal_capacity_gap=bool(state.get('completed', False)),
                            )
                        except Exception as exc:
                            post_gather_errors.append(
                                f"gathered {uuid}: {type(exc).__name__}: {exc}"
                            )
                # The token pages are shared, but the QueryBook metadata is not.
                # Repair local mirrors from the canonical owner state before
                # Phase 4 can call begin_reentry_turn on all ranks. Skip when
                # this rank is the sole owner (G==1 local seq).
                if not is_local or ctx.facts.attn_tp_size > 1:
                    seq = ctx.sched.pool.get_sequence(uuid)
                    if seq is not None:
                        try:
                            _sync_trajectory_metadata(ctx, seq, state)
                        except Exception as exc:
                            post_gather_errors.append(
                                f"trajectory {uuid}: {type(exc).__name__}: {exc}"
                            )

            _err_dev = getattr(ctx.facts, "device", None)
            if _gloo_group is not None and callable(getattr(dist, "all_reduce", None)):
                _err_flag = torch.tensor(
                    [1 if post_gather_errors else 0], dtype=torch.int32
                )
                if probe is None:
                    dist.all_reduce(_err_flag, group=_gloo_group)
                elif not bounded_all_reduce(
                    _err_flag, op=dist.ReduceOp.SUM, probe=probe, group=_gloo_group,
                ):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary error check")
                _need_err_gather = int(_err_flag.item()) != 0
            elif (
                callable(getattr(dist, "all_reduce", None))
                and callable(getattr(dist, "is_initialized", None))
                and dist.is_initialized()
                and getattr(_err_dev, "type", None) == "cuda"
            ):
                _err_flag = torch.tensor(
                    [1 if post_gather_errors else 0], dtype=torch.int32, device=_err_dev
                )
                dist.all_reduce(_err_flag)
                _need_err_gather = int(_err_flag.item()) != 0
            else:
                _need_err_gather = True
            if _need_err_gather:
                post_gather_reports = [None] * ctx.facts.world_size
                dist.all_gather_object(
                    post_gather_reports, post_gather_errors, **_gloo_obj_kwargs
                )
                post_gather_failures = [
                    f"rank {rank_idx}: {error}"
                    for rank_idx, errors in enumerate(post_gather_reports)
                    for error in (errors or [])
                ]
                if post_gather_failures:
                    raise RuntimeError(
                        "[SCHED_INVARIANT] gathered boundary state validation failed: "
                        + " | ".join(post_gather_failures)
                    )

        # ========== RANK 0 COMPUTES ALL DECISIONS ==========
        # Only rank 0 makes batching decisions. All other ranks receive via broadcast.
        # This eliminates desync from independent decision-making.
        # The worker owns the mirrored coordinator for DSA.  Using the engine's
        # primary view here would let a partial primary/aux growth split escape the
        # coordinator's transaction guard.
        worker_view = (
            kv_state.host_paged_kv_worker_view
            if kv_state is not None and kv_state.host_paged_kv_worker_view is not None
            else ctx.host_view
        )
        if worker_view is None:
            worker_view = getattr(ctx.core_engine, "host_paged_kv_worker_view", None)
        single_node_host_stats = getattr(ctx.facts.rank_ctx, "num_nodes", 1) == 1
        per_node_host_stats = (
            None
            if single_node_host_stats
            else kv._gather_host_kv_stats_by_node(
                ctx, worker_view, need_reclaimable=need_reclaimable, **wait_kwargs
            )
        )

        if ctx.facts.rank == 0:
            try:
                _compute_kwargs = (
                    {"per_rank_free_state_slots": per_rank_free_state_slots}
                    if per_rank_free_state_slots
                    else {}
                )
                decisions = _compute_decisions(ctx, kv, resolved_max_rank_bsz,
                    decode_uuids, global_seq_state, global_candidate_info,
                    per_rank_free, per_rank_total, chunk_size,
                    kv._gather_host_kv_stats_by_node(
                        ctx, worker_view, need_reclaimable=need_reclaimable, **wait_kwargs
                    )
                    if single_node_host_stats
                    else per_node_host_stats,
                    **_compute_kwargs,
                )
            except Exception as exc:
                # Rank 0 owns the pure planner, but a malformed gathered state
                # must become a broadcast scheduler error rather than strand peers
                # waiting in the decision broadcast.
                logging.exception("Rank 0 boundary planner failed")
                decisions = BoundaryDecisions(
                    completed_uuids=[], active_uuids=[], host_growth_uuids=[],
                    host_growth_pages=[], growth_feasible=False,
                    host_evicted_uuids=[], onhold_uuids=[],
                    seqs_needing_extension=[], new_load_uuids=[],
                    decode_uuids_final=[],
                    scheduler_error=(
                        "[SCHED_INVARIANT] rank-0 boundary planner failed: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
        else:
            decisions = None

        # ========== PHASE 3: BROADCAST DECISIONS ==========
        decisions_list = [decisions]
        if probe is None:
            _bcast_group = _gloo_group
            _bcast_kwargs = {"group": _bcast_group} if _bcast_group is not None else {}
            dist.broadcast_object_list(decisions_list, src=0, **_bcast_kwargs)
        elif not bounded_broadcast_object_list(
            decisions_list,
            src=0,
            rank=ctx.facts.rank,
            device=ctx.facts.device,
            probe=probe,
            group=_gloo_group,
        ):
            raise BoundedCollectiveShutdown("cohort shutdown during boundary decision broadcast")
        decisions = decisions_list[0]
        if decisions.scheduler_error:
            raise RuntimeError(f"Rank {ctx.facts.rank}: {decisions.scheduler_error}")

        timing.num_completed = len(decisions.completed_uuids)
        timing.num_onhold = len(decisions.onhold_uuids)

        return decisions, global_seq_state, worker_view, chunk_size, t0
