"""Serve-group host-KV, prefix-state, segment, and trajectory mirroring for prefill.

Moves the G>1 serve-group mirror collective out of ``BatchGenWorker`` into a
CPU-importable L3 module bound directly to single-writer state owners
(``RankContext``, ``PrefillRuntimeState``, ``PrefixReuseState``, and
``TrajectoryStore``) with a declared K15 contract. Every rank participates in
the ``all_gather_object`` outside the leader branch, folds committed trajectory
session summaries before the leader's early return, and followers install their
leader's page tables, pooled segments, prefix states, recurrent record arenas,
and frontier mirror payloads.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Mirror the serve-group leader's host-KV page tables, prefix states, "
        "pooled segments, recurrent record arenas, and trajectory frontier "
        "payloads onto followers at prefill configuration time."
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.decode_dp_group",
        "batchgen.prefix_reuse.prefill",
        "batchgen.prefix_reuse.wave_runtime",
        "batchgen.worker.prefill_state",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.rank_context",
        "batchgen.worker.trajectory_store",
    ),
}

import logging
from typing import Any, Callable, List, Optional


def mirror_group_host_kv(
    *,
    uuids: List[str],
    trajectory: bool = False,
    rank_ctx: Any,
    global_batch: Any,
    host_views: dict,
    prefill_state: Any,
    prefix_reuse: Any,
    traj_store: Any,
    prefix_states: Optional[dict] = None,
    group_size: Optional[int] = None,
    kv_state: Any = None,
    core_engine: Any = None,
    parallel_manager: Any = None,
    model_context_length: Optional[int] = None,
    finalize_trajectory_frontiers: Optional[Callable[[], None]] = None,
    reserve_trajectory_arenas: Optional[Callable[[List[str]], dict]] = None,
    adopt_mirrored_trajectory_arenas: Optional[Callable[[dict], None]] = None,
    get_recurrent_record_store: Optional[Callable[[], Any]] = None,
    dist_module: Optional[Any] = None,
    tap_store: Optional[Any] = None,
) -> None:
    """Copy the serve-group leader's host-KV bookkeeping onto its followers.

    No-op for ``group_size <= 1``. For ``group_size > 1`` every rank reaches
    the collective: the gather sits unconditionally outside the leader branch
    and every rank folds all leaders' frontier session summaries before the
    leader returns.
    """
    effective_group_size = int(
        rank_ctx.decode_group_size if group_size is None else group_size
    )
    if effective_group_size <= 1:
        return
    rank = int(rank_ctx.rank)
    world_size = int(rank_ctx.world_size)
    local_world_size = int(rank_ctx.local_world_size)
    owns_host_kv = rank_ctx.owns_host_kv
    wave = None if prefill_state is None else prefill_state.pool_wave
    active_prefix_states = (
        prefix_reuse.prefix_sequence_states
        if prefix_states is None
        else prefix_states
    )

    if dist_module is None:
        import torch.distributed as dist_module

    from batchgen.decode_dp_group import (
        host_kv_owner_rank,
        host_page_table_payload,
        install_host_page_tables,
        require_serve_group_within_node,
    )
    from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

    require_serve_group_within_node(effective_group_size, local_world_size)

    group_geometry = None
    if trajectory:
        group_geometry = traj_store.group_geometry(
            decode_attn_tp_size=effective_group_size, rank=rank
        )
        if finalize_trajectory_frontiers is not None:
            finalize_trajectory_frontiers()
        elif callable(getattr(traj_store, "finalize_frontiers", None)):
            traj_store.finalize_frontiers(rank_ctx=rank_ctx)

    payload = None
    if uuids and all(
        owns_host_kv(global_batch.get_sequence(uuid)) for uuid in uuids
    ):
        segments = None
        if wave is not None:
            from batchgen.prefix_reuse.wave_runtime import (
                segment_mirror_payload,
            )

            segments = segment_mirror_payload(wave)
        page_tables = host_page_table_payload(global_batch, host_views, uuids)
        global_ids = page_tables["global_ids"]
        prefix = {}
        for global_id in global_ids:
            state = active_prefix_states.get(global_id)
            if state is None:
                continue
            prefix[global_id] = (
                int(state.attached_tokens),
                int(state.compute_cached_tokens),
                {
                    group_id: tuple(
                        int(page)
                        for page in state.shared_page_ids_for_group(group_id)
                    )
                    for group_id in host_views
                },
                int(state.trajectory_restore_boundary),
            )
        record_store = None if traj_store is None else traj_store.kda_record_store
        kda_records = (
            {}
            if record_store is None
            else record_store.mirror_payload([
                int(global_batch.get_sequence(uuid).global_idx)
                for uuid in uuids
            ])
        )
        if trajectory:
            if reserve_trajectory_arenas is not None:
                frontier_arenas = reserve_trajectory_arenas(uuids)
            elif callable(getattr(traj_store, "reserve_arenas", None)):
                frontier_arenas = traj_store.reserve_arenas(
                    uuids,
                    global_batch=global_batch,
                    rank_ctx=rank_ctx,
                    kv_state=kv_state,
                    prefix_reuse=prefix_reuse,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                    group_geometry=group_geometry,
                )
            else:
                frontier_arenas = {}
        else:
            frontier_arenas = {}
        frontier_restores = {}
        frontier_sessions = {}
        if trajectory:
            gs, _gr, is_ldr = group_geometry
            frontier_restores = traj_store.restore_payload(
                group_size=gs,
                is_leader=is_ldr,
                planned_boundary_for=lambda gid: (
                    0
                    if (
                        st := prefix_reuse.prefix_sequence_states.get(int(gid))
                    )
                    is None
                    else int(st.trajectory_restore_boundary)
                ),
            )
            frontier_sessions = traj_store.session_summary(
                group_size=gs, is_leader=is_ldr, rank=rank
            )
        payload = {
            **page_tables,
            "prefix": prefix,
            "segments": segments,
            "kda_records": kda_records,
            "frontier_arenas": frontier_arenas,
            "frontier_restores": frontier_restores,
            "frontier_sessions": frontier_sessions,
            "spec_taps": {} if tap_store is None else tap_store.mirror_payload(uuids),
        }
    if payload is None and trajectory:
        gs, _gr, is_ldr = group_geometry
        summary = traj_store.session_summary(
            group_size=gs, is_leader=is_ldr, rank=rank
        )
        if summary:
            payload = {"frontier_sessions": summary}

    gathered = [None] * world_size
    dist_module.all_gather_object(gathered, payload)

    if trajectory:
        traj_store.fold_session_groups(gathered, rank=rank)

    leader = host_kv_owner_rank(
        rank // effective_group_size, effective_group_size
    )
    if leader == rank:
        return
    entry = gathered[leader]
    if entry is None or "global_ids" not in entry:
        if uuids:
            raise RuntimeError(
                f"Rank {rank}: serve-group leader {leader} mirrored no "
                f"host KV for the {len(uuids)} sequences this rank serves"
            )
        return
    install_host_page_tables(host_views, entry)
    if tap_store is not None:
        tap_store.adopt_mirror(entry.get("spec_taps") or {})
    segments = entry.get("segments")
    if (segments is None) != (wave is None):
        raise RuntimeError(
            f"Rank {rank}: serve-group leader {leader} planned "
            f"{'a' if segments is not None else 'no'} prefix pool wave while "
            f"this rank planned {'one' if wave is not None else 'none'}"
        )
    if segments is not None:
        from batchgen.prefix_reuse.wave_runtime import install_mirrored_segments

        install_mirrored_segments(wave, segments, host_views)
    for global_id, (attached, cached, shared, restore) in entry["prefix"].items():
        state = PrefixCacheSequenceState(
            lookup_result=None,
            attached_tokens=attached,
            compute_cached_tokens=cached,
            planned_shared_page_ids={
                int(group_id): tuple(pages)
                for group_id, pages in shared.items()
            },
            trajectory_restore_boundary=int(restore),
        )
        active_prefix_states[global_id] = state
        prefix_reuse.install_state(global_id, state)
    kda_records = entry.get("kda_records") or {}
    if kda_records:
        if get_recurrent_record_store is not None:
            record_store = get_recurrent_record_store()
        elif traj_store is not None:
            record_store = traj_store.kda_record_store
            if (
                record_store is None
                and kv_state is not None
                and model_context_length is not None
                and callable(
                    getattr(traj_store, "get_or_build_kda_record_store", None)
                )
            ):
                record_store = traj_store.get_or_build_kda_record_store(
                    rank_ctx=rank_ctx,
                    kv_state=kv_state,
                    prefix_reuse=prefix_reuse,
                    model_context_length=model_context_length,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                )
        else:
            record_store = None
        if record_store is None:
            raise RuntimeError(
                f"Rank {rank}: the serve-group leader mirrored "
                f"{len(kda_records)} KDA record arena(s) but this rank has no "
                "KDA state pool to serve them with"
            )
        record_store.adopt(kda_records)
    if trajectory:
        traj_store.set_pass_mirror(
            arena_payload=entry.get("frontier_arenas") or {},
            mirrored_restores=entry.get("frontier_restores") or {},
        )
        if adopt_mirrored_trajectory_arenas is not None:
            adopt_mirrored_trajectory_arenas(
                traj_store.trajectory_arena_payload
            )
        elif (
            traj_store.trajectory_arena_payload
            and callable(getattr(traj_store, "adopt_mirrored_arenas", None))
        ):
            committer = getattr(traj_store, "trajectory_frontier_committer", None)
            if committer is None and callable(
                getattr(traj_store, "get_or_build_committer", None)
            ):
                committer = traj_store.get_or_build_committer(
                    rank_ctx=rank_ctx,
                    kv_state=kv_state,
                    prefix_reuse=prefix_reuse,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                )
            traj_store.adopt_mirrored_arenas(
                traj_store.trajectory_arena_payload, committer=committer
            )
        if (
            traj_store.trajectory_arena_payload
            or traj_store.trajectory_mirrored_restores
        ):
            logging.info(
                "[TRAJECTORY_FRONTIER] Rank %s group_rank=%s adopted %s arena(s) "
                "and %s mirrored restore(s) from serve-group leader %s",
                rank,
                group_geometry[1],
                len(traj_store.trajectory_arena_payload),
                len(traj_store.trajectory_mirrored_restores),
                leader,
            )
