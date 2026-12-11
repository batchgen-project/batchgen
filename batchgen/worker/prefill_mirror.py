"""Serve-group host-KV, prefix-state, segment, and trajectory mirroring for prefill.

Moves the G>1 serve-group mirror collective out of ``BatchGenWorker`` into a
CPU-importable L3 module with explicit typed inputs and a declared K15
contract. Every rank participates in the ``all_gather_object`` outside the
leader branch, folds committed trajectory session summaries before the leader's
early return, and followers install their leader's page tables, pooled
segments, prefix states, KDA record arenas, and frontier mirror payloads.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Mirror the serve-group leader's host-KV page tables, prefix states, "
        "pooled segments, KDA record arenas, and trajectory frontier payloads "
        "onto followers at prefill configuration time."
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.decode_dp_group",
        "batchgen.prefix_reuse.prefill",
        "batchgen.prefix_reuse.wave_runtime",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.trajectory_store",
    ),
}

import logging
from typing import Any, Callable, List, Optional


def mirror_group_host_kv(
    *,
    uuids: List[str],
    prefix_states: dict,
    trajectory: bool,
    group_size: int,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    local_world_size: Optional[int] = None,
    global_batch: Any,
    host_views: dict,
    wave: Any,
    prefix_state_owner: Any,
    traj_store: Any,
    owns_host_kv: Optional[Callable[[Any], bool]] = None,
    finalize_trajectory_frontiers: Optional[Callable[[], None]] = None,
    recurrent_record_mirror_payload: Callable[[List[str]], dict],
    adopt_recurrent_record_mirror: Callable[[dict], None],
    reserve_trajectory_arenas: Optional[Callable[[List[str]], dict]] = None,
    trajectory_restore_payload: Optional[Callable[[], dict]] = None,
    trajectory_session_summary: Optional[Callable[[], dict]] = None,
    fold_trajectory_session_groups: Optional[Callable[[list], None]] = None,
    adopt_mirrored_trajectory_arenas: Optional[Callable[[dict], None]] = None,
    trajectory_group_geometry: Optional[Callable[[], tuple]] = None,
    rank_ctx: Optional[Any] = None,
    dist_module: Optional[Any] = None,
) -> None:
    """Copy the serve-group leader's host-KV bookkeeping onto its followers.

    No-op for ``group_size <= 1``. For ``group_size > 1`` every rank reaches
    the collective: the gather sits unconditionally outside the leader branch
    and every rank folds all leaders' frontier session summaries before the
    leader returns.
    """
    if group_size <= 1:
        return
    if rank_ctx is not None:
        if rank is None:
            rank = rank_ctx.rank
        if world_size is None:
            world_size = rank_ctx.world_size
        if local_world_size is None:
            local_world_size = rank_ctx.local_world_size
        if owns_host_kv is None:
            owns_host_kv = rank_ctx.owns_host_kv
    if dist_module is None:
        import torch.distributed as dist_module

    from batchgen.decode_dp_group import (
        host_kv_owner_rank,
        host_page_table_payload,
        install_host_page_tables,
        require_serve_group_within_node,
    )
    from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

    require_serve_group_within_node(group_size, local_world_size)

    if trajectory:
        if trajectory_group_geometry is None:
            def trajectory_group_geometry():
                return traj_store.group_geometry(
                    decode_attn_tp_size=group_size, rank=rank
                )
        if trajectory_restore_payload is None:
            def trajectory_restore_payload():
                gs, _gr, is_ldr = trajectory_group_geometry()
                return traj_store.restore_payload(
                    group_size=gs,
                    is_leader=is_ldr,
                    planned_boundary_for=lambda gid: (
                        0
                        if (st := prefix_state_owner.prefix_sequence_states.get(int(gid))) is None
                        else int(st.trajectory_restore_boundary)
                    ),
                )
        if trajectory_session_summary is None:
            def trajectory_session_summary():
                gs, _gr, is_ldr = trajectory_group_geometry()
                return traj_store.session_summary(
                    group_size=gs, is_leader=is_ldr, rank=rank
                )
        if fold_trajectory_session_groups is None:
            def fold_trajectory_session_groups(items):
                traj_store.fold_session_groups(items, rank=rank)
        finalize_trajectory_frontiers()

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
            state = prefix_states.get(global_id)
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
        payload = {
            **page_tables,
            "prefix": prefix,
            "segments": segments,
            "kda_records": recurrent_record_mirror_payload(uuids),
            "frontier_arenas": (
                reserve_trajectory_arenas(uuids) if trajectory else {}
            ),
            "frontier_restores": (
                trajectory_restore_payload() if trajectory else {}
            ),
            "frontier_sessions": (
                trajectory_session_summary() if trajectory else {}
            ),
        }
    if payload is None and trajectory:
        summary = trajectory_session_summary()
        if summary:
            payload = {"frontier_sessions": summary}

    gathered = [None] * world_size
    dist_module.all_gather_object(gathered, payload)

    if trajectory:
        fold_trajectory_session_groups(gathered)

    leader = host_kv_owner_rank(rank // group_size, group_size)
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
        prefix_states[global_id] = state
        prefix_state_owner.install_state(global_id, state)
    adopt_recurrent_record_mirror(entry.get("kda_records") or {})
    if trajectory:
        traj_store.set_pass_mirror(
            arena_payload=entry.get("frontier_arenas") or {},
            mirrored_restores=entry.get("frontier_restores") or {},
        )
        adopt_mirrored_trajectory_arenas(traj_store.trajectory_arena_payload)
        if traj_store.trajectory_arena_payload or traj_store.trajectory_mirrored_restores:
            logging.info(
                "[TRAJECTORY_FRONTIER] Rank %s group_rank=%s adopted %s arena(s) "
                "and %s mirrored restore(s) from serve-group leader %s",
                rank,
                trajectory_group_geometry()[1],
                len(traj_store.trajectory_arena_payload),
                len(traj_store.trajectory_mirrored_restores),
                leader,
            )
