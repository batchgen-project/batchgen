"""Host storage lifecycle for per-sequence KDA state.

Responsibility: Coordinate host record allocation, offload, restore and release for recurrent sequences.
Owns: None (stateless).
Depends on: Host KV coordination, KDA record maps and trajectory storage.
Out of scope: Owning record storage or implementing recurrent kernels.

Every sequence of a model with recurrent state goes through the host on ONE
path, with no gate: its record pages are reserved at prefill admission, the
state is written into its per-sequence record at the REAL prefill end and the
prefill GPU slot is freed, decode admission restores the record into a live
slot of the decode layout and releases the now-stale prefill-end host record
once every rank in the decode group has finished its H2D DMA, and growth
eviction or completion releases any remaining pre-decode record pages together
with the sequence's host KV.

Responsibility: Coordinate worker-side KDA state offload, slot release, decode
restore, post-restore host record release, restart orphan cleanup, and
completion/eviction record release against a caller-provided record store.
Owns: Pure lifecycle orchestration helpers over a ``KDARecordStore`` and
durable shared record map.
Depends on: Standard library logging/typing, ``batchgen.worker.sync`` (CPU
Gloo control group for multi-rank post-restore barriers), and duck-typed
store, allocator, and shared-map collaborators passed by the worker.
Out of scope: GPU buffer allocation, CUDA stream management, and worker state
ownership.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Worker-side per-sequence KDA recurrent host-record allocation, offload, restore, and release helpers.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.prefix_reuse.kda_record_map",
        "batchgen.prefix_reuse.trajectory_commit",
        "batchgen.worker.sync",
    ),
}

import logging
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple


def enqueue_prefill_offload_states(
    store,
    sequences: Sequence[Tuple[int, int]],
) -> Tuple[int, ...]:
    """Enqueue async D2H offload for a completed prefill micro-batch."""
    if store is None or not sequences:
        return ()
    begin_fn = getattr(store, "begin_prefill_offload_batch", None)
    if not callable(begin_fn):
        return ()
    return begin_fn(sequences)


def offload_prefill_states(
    store,
    sequences: Sequence[Tuple[int, int]],
) -> Tuple[int, ...]:
    """Wait for this rank's prefill transfers and owned unit writes.

    ``sequences`` is ``[(global_sequence_id, true_token_count), ...]`` for the
    rows this rank computed. The worker frees slots after the distributed
    prefill barrier, when the other ranks' units and owner entry also exist.
    """
    if store is None or not sequences:
        return ()
    finish_fn = getattr(store, "finish_prefill_offload_batch", None)
    if callable(finish_fn):
        return finish_fn(sequences)
    return store.write_rank_units_batch(sequences)


def drain_prefill_offload_states(store) -> None:
    """Drain any in-flight async prefill KDA offloads during error cleanup."""
    if store is None:
        return
    drain_fn = getattr(store, "drain_async_prefill_offloads", None)
    if callable(drain_fn):
        drain_fn()


def free_prefill_states(
    store,
    free_kda_sequences,
    written: Sequence[int],
    *,
    rank: int,
    logger=logging,
) -> None:
    """Release a finished wave's slots after the distributed prefill barrier."""
    if not written:
        return
    store.require_prefill_records_written(written)
    free_kda_sequences(written)
    logger.info(
        "[KDA_RECORD] rank=%s prefill end: %s sequence state(s) offloaded "
        "to host records; GPU slots freed",
        rank,
        len(written),
    )


@dataclass
class PendingKDARestore:
    """In-flight async decode KDA restore launched at load-launch (ll)."""

    store: object
    sequence_ids: Tuple[int, ...]
    group_size: int
    group_rank: int
    rank: int
    store_handle: object | None = None
    done_event: object | None = None
    logger: object = logging
    finished: bool = False


def begin_restore_decode_states(
    store,
    sequence_ids: Iterable[int],
    *,
    group_size: int,
    group_rank: int,
    rank: int,
    logger=logging,
) -> Optional[PendingKDARestore]:
    """Launch async decode-admission KDA restore on dedicated transfer/unpack streams.

    Skips sequences that already hold a live GPU state slot (such as ON_HOLD
    re-entries). Returns ``None`` when ``store`` is ``None`` or no sequences
    require restoration; otherwise returns a ``PendingKDARestore`` tracking the
    launched ``sequence_ids`` for completion in ``finish_restore_decode_states``.
    """
    if store is None:
        return None
    pending: list[int] = []
    for sequence_id in sequence_ids:
        sid = int(sequence_id)
        if store.state_writer_has_slot(sid):
            continue
        pending.append(sid)
    if not pending:
        return None
    g_size = int(group_size)
    g_rank = int(group_rank)
    begin_fn = getattr(store, "begin_restore_rank_units_batch", None)
    store_handle = (
        begin_fn(pending, group_size=g_size, group_rank=g_rank)
        if callable(begin_fn)
        else None
    )
    return PendingKDARestore(
        store=store,
        sequence_ids=tuple(pending),
        group_size=g_size,
        group_rank=g_rank,
        rank=int(rank),
        store_handle=store_handle,
        logger=logger,
    )


def finish_restore_decode_states(
    ctx,
    pending_handle: Optional[PendingKDARestore],
    *,
    logger=None,
) -> int:
    """Complete an in-flight decode KDA restore without CPU synchronization.

    Issues ``compute_stream.wait_event(...)`` via the underlying store/transfer,
    finishes slot/record bookkeeping, logs the wave summary, and returns the
    number of sequences restored. Safe no-op returning ``0`` when
    ``pending_handle`` is ``None``.
    """
    del ctx  # Contract parameter for worker callers; bookkeeping is stateless.
    if pending_handle is None:
        return 0
    if pending_handle.finished:
        raise RuntimeError("pending KDA decode restore was already finished")
    pending_handle.finished = True
    store = pending_handle.store
    if pending_handle.store_handle is not None:
        store.finish_restore_rank_units_batch(pending_handle.store_handle)
        pending_handle.done_event = getattr(
            getattr(pending_handle.store_handle, "writer_handle", None),
            "done_event",
            None,
        )
    else:
        store.restore_rank_units_batch(
            pending_handle.sequence_ids,
            group_size=pending_handle.group_size,
            group_rank=pending_handle.group_rank,
        )
        pending_handle.done_event = getattr(
            store, "last_restore_done_event", None
        )
    log = logger if logger is not None else pending_handle.logger
    log.info(
        "[KDA_RECORD] rank=%s decode admission: restored %s sequence "
        "state(s) from host records",
        pending_handle.rank,
        len(pending_handle.sequence_ids),
    )
    return len(pending_handle.sequence_ids)


def abort_restore_decode_states(
    pending_handle: Optional[PendingKDARestore],
) -> None:
    """Drain and roll back an in-flight async decode KDA restore."""
    if pending_handle is None or pending_handle.finished:
        return
    pending_handle.finished = True
    if pending_handle.store_handle is not None:
        abort_fn = getattr(
            pending_handle.store, "abort_restore_rank_units_batch", None
        )
        if callable(abort_fn):
            abort_fn(pending_handle.store_handle)


def restore_decode_states(
    store,
    sequence_ids: Iterable[int],
    *,
    group_size: int,
    group_rank: int,
    rank: int,
    logger=logging,
) -> Tuple[int, ...]:
    """Decode admission: restore every entering sequence from its record.

    A sequence that still holds a live slot (an ON_HOLD re-entry, or a row
    already decoding) carries newer state than its record and is left alone;
    a first entry from PREFILLED holds no slot -- its prefill end freed it --
    and restores from the record into a slot of the DECODE layout.  A row
    with neither a live slot nor a record is state loss and raises by name
    inside the store.
    """
    pending = begin_restore_decode_states(
        store,
        sequence_ids,
        group_size=group_size,
        group_rank=group_rank,
        rank=rank,
        logger=logger,
    )
    if pending is None:
        return ()
    finish_restore_decode_states(None, pending, logger=logger)
    return pending.sequence_ids


def _sync_restore_done_event(done_event) -> None:
    """Wait on CPU for this rank's KDA transfer completion event only."""
    if done_event is None:
        return
    sync_fn = getattr(done_event, "synchronize", None)
    if callable(sync_fn):
        sync_fn()


def _barrier_decode_group(
    *,
    group_size: int,
    world_size: int,
    dist_mod=None,
    barrier_fn=None,
) -> None:
    """Run a lightweight CPU Gloo barrier across ranks before freeing shared Host KDA pages.

    In TP>1 (``group_size > 1``), every rank in the decode group reads its head
    unit slice from the owner rank's shared Host KDA record pages via async H2D
    DMA. The owner must not return those pages to the Host KV free pool until
    every peer has synchronized its own transfer event and crossed this barrier.
    """
    if barrier_fn is not None:
        if int(group_size) > 1:
            barrier_fn()
        return
    if int(group_size) <= 1 or int(world_size) <= 1:
        return
    if dist_mod is None:
        import torch.distributed as dist_mod
    is_init = getattr(dist_mod, "is_initialized", None)
    if not (callable(is_init) and is_init()):
        return
    from batchgen.worker.sync import get_cpu_control_group

    gloo_group = get_cpu_control_group(int(world_size), dist_mod=dist_mod)
    if gloo_group is not None:
        dist_mod.barrier(group=gloo_group)
    else:
        dist_mod.barrier()


def release_restored_decode_records(
    store,
    sequence_ids: Iterable[int],
    *,
    group_size: int = 1,
    world_size: int = 1,
    rank: int = 0,
    done_event=None,
    sequences: Iterable[object] = (),
    dist_mod=None,
    barrier_fn=None,
    logger=logging,
) -> int:
    """Release stale prefill-end Host KDA records after decode GPU restore.

    Once a sequence's KDA state has been restored into its live GPU decode
    slot, the prefill-end Host KDA record is dead: ``ON_HOLD`` preserves the
    live GPU slot, ``d2p`` / ``p2d`` parks the decode ``KDAStateGPUManager``
    in place on GPU, and eviction/re-prefill allocates a fresh record from
    scratch.

    Synchronization contract (zero DMA race, zero device-wide sync):
    1. Synchronize this rank's KDA transfer completion event on CPU
       (``done_event.synchronize()`` — never ``torch.cuda.synchronize()``).
    2. When ``group_size > 1``, every rank in ``world_size`` enters the
       lightweight CPU Gloo barrier (``get_cpu_control_group``) — even when
       this rank's local ``sequence_ids`` is empty under DP>1 — guaranteeing
       all G readers finished their H2D DMAs before the owner frees Host pages.
    3. Idempotently release owned Host KDA pages (batched) and drop follower
       mirrors via ``store.release_records(..., mark_released_after_restore=True)``.
    4. Deterministically zero ``seq.kda_record_pages = 0`` for every sequence
       in ``sequences`` on all ranks so ``BoundaryPlanner`` eviction-benefit
       math never over-counts freed pages.
    """
    if store is None:
        return 0
    release_fn = getattr(store, "release_records", None)
    if not callable(release_fn):
        return 0
    sids = tuple(int(sid) for sid in sequence_ids)
    ev = done_event
    if sids:
        if ev is None:
            ev = getattr(store, "last_restore_done_event", None)
        _sync_restore_done_event(ev)
        clear_ev = getattr(store, "clear_last_restore_done_event", None)
        if callable(clear_ev):
            clear_ev()
    _barrier_decode_group(
        group_size=int(group_size),
        world_size=int(world_size),
        dist_mod=dist_mod,
        barrier_fn=barrier_fn,
    )
    released_pages = (
        int(release_fn(sids, mark_released_after_restore=True))
        if sids
        else 0
    )
    for seq in sequences:
        if seq is not None and getattr(seq, "kda_record_pages", 0):
            seq.kda_record_pages = 0
    if released_pages or sids:
        logger.info(
            "[KDA_RECORD] rank=%s decode restore release: released %s "
            "host record page(s) for %s restored sequence(s)",
            rank,
            released_pages,
            len(sids),
        )
    return released_pages


def offload_wave_prefill_states(
    traj_store,
    seq_table,
    global_batch,
    local_sequence_ids: Iterable[int],
    *,
    rank_ctx,
    kv_state=None,
    prefix_reuse=None,
    core_engine=None,
    model_context_length: Optional[int] = None,
    parallel_manager=None,
    logger=logging,
) -> Tuple[int, ...]:
    """Direct-owner prefill-end offload: write every row's KDA record, free slots."""
    local_ids = list(local_sequence_ids)
    if not local_ids:
        return ()
    store = traj_store.kda_record_store
    if (
        store is None
        and kv_state is not None
        and model_context_length is not None
    ):
        store = traj_store.get_or_build_kda_record_store(
            rank_ctx=rank_ctx,
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            model_context_length=model_context_length,
            core_engine=core_engine,
            parallel_manager=parallel_manager,
        )
    if store is None:
        return ()
    local_to_uuid = seq_table.local_to_uuid
    sequences = []
    for local_idx in local_ids:
        uuid = local_to_uuid.get(local_idx)
        seq = global_batch.get_sequence(uuid) if uuid is not None else None
        if seq is None:
            continue
        sequences.append((int(seq.global_idx), int(seq.prompt_length)))
    return offload_prefill_states(store, sequences)


def restore_wave_decode_states(
    traj_store,
    seq_table,
    global_batch,
    decode_uuids: Iterable[str],
    *,
    rank_ctx,
    kv_state=None,
    prefix_reuse=None,
    core_engine=None,
    model_context_length: Optional[int] = None,
    parallel_manager=None,
    logger=logging,
) -> Tuple[int, ...]:
    """Direct-owner decode-admission restore: hydrate first-entry rows from records."""
    store = traj_store.kda_record_store
    if (
        store is None
        and kv_state is not None
        and model_context_length is not None
    ):
        store = traj_store.get_or_build_kda_record_store(
            rank_ctx=rank_ctx,
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            model_context_length=model_context_length,
            core_engine=core_engine,
            parallel_manager=parallel_manager,
        )
    if store is None:
        return ()
    group_size, group_rank, _is_leader = traj_store.group_geometry(
        decode_attn_tp_size=rank_ctx.decode_group_size,
        rank=rank_ctx.rank,
    )
    decode_uuid_list = list(decode_uuids)
    uuid_to_local = seq_table.uuid_to_local
    sequence_ids = [
        int(global_batch.get_sequence(uuid).global_idx)
        for uuid in decode_uuid_list
        if uuid in uuid_to_local
    ]
    restored = restore_decode_states(
        store,
        sequence_ids,
        group_size=group_size,
        group_rank=group_rank,
        rank=rank_ctx.rank,
        logger=logger,
    )
    release_restored_decode_records(
        store,
        restored,
        group_size=group_size,
        world_size=rank_ctx.world_size,
        rank=rank_ctx.rank,
        sequences=[
            global_batch.get_sequence(uuid) for uuid in decode_uuid_list
        ],
        logger=logger,
    )
    return restored


def release_restart_orphans(
    shared_map,
    arena_allocator,
    live_sequence_ids: Iterable[int] = (),
    *,
    rank: int,
    logger=logging,
) -> int:
    """Pool startup: release the records a dead worker cohort left behind.

    ``shared_map`` is the node's durable sequence-id -> pages map read back
    from the shared region (``None`` when nothing was ever persisted -- a
    first cohort, or a model without recurrent state).  Runs on ONE rank
    per node, after the host KV views attach and before any admission; the
    server's readiness barrier orders it before every rank's store build.

    The sweep first opens a new cohort generation, then walks every entry
    of the previous ones:

    * a sequence in ``live_sequence_ids`` keeps its entry -- the new
      cohort's stores rehydrate it, so its record stays readable.  The
      restart route today fails every in-flight batch, so
      the live set is empty; the parameter is the seam a future
      keep-sequences restart passes its survivors through.
    * a dead sequence with a RETAINED record is the orphan this sweep
      exists for: its pages are prefix-resident and named by the map
      alone, so they are released back to the Host pool here, exactly
      ``pages_per_group`` per record per group.
    * a dead sequence with an unretained record only drops its entry: its
      pages were still chain-owned by the arena's pseudo row, which the
      server's cohort reconcile (``release_all_sequences``) already
      recovered before this cohort spawned -- releasing them again here
      would double-free.

    Returns the resident pages released (per group, the same unit the
    store's ``release`` reports).
    """

    if shared_map is None:
        return 0
    live = {int(sequence_id) for sequence_id in live_sequence_ids}
    generation = shared_map.bump_generation()
    released_pages = 0
    released: list[int] = []
    dropped: list[int] = []
    kept: list[int] = []
    for sid, entry in sorted(shared_map.entries().items()):
        if int(entry.generation) == int(generation):
            # Written after the bump: not this sweep's to judge.
            continue
        if int(sid) in live:
            kept.append(int(sid))
            continue
        if entry.retained:
            arena_allocator.release(entry.to_arena())
            released_pages += int(entry.pages_per_group)
            released.append(int(sid))
        else:
            dropped.append(int(sid))
        shared_map.remove(int(sid))
    if released or dropped or kept:
        logger.info(
            "[KDA_RECORD] rank=%s pool restart recovery: released %s "
            "orphaned record page(s) of %s dead sequence(s) %s; dropped %s "
            "unretained entry/entries %s (pages already recovered by the "
            "cohort reconcile); kept %s surviving record(s) %s",
            rank,
            released_pages,
            len(released),
            released,
            len(dropped),
            dropped,
            len(kept),
            kept,
        )
    return released_pages


def recover_restart_orphans(
    *,
    local_rank: int,
    rank: int,
    memfd_identity: Tuple[int, int],
    host_view,
    page_tokens: int,
    host_page_bytes_all_layers: int,
    next_pseudo_sid,
    logger=logging,
) -> int:
    """Attach the persisted KDA record map on local rank 0 and release orphans."""
    if local_rank != 0:
        return 0
    creator_pid, memfd_fd = memfd_identity
    if memfd_fd < 0:
        return 0
    from batchgen.kv_cache.dual_host_kv_coordinator import DualHostKVCoordinator
    from batchgen.prefix_reuse.kda_record_map import (
        KDARecordSharedMap,
        attach_kda_record_map_region,
    )
    from batchgen.prefix_reuse.trajectory_commit import (
        HostKVSnapshotArenaAllocator,
    )

    region = attach_kda_record_map_region(
        creator_pid=creator_pid, memfd_fd=memfd_fd
    )
    if region is None:
        return 0
    try:
        shared_map = KDARecordSharedMap.from_existing(
            region.buffer, lock=region
        )
        views = (
            host_view.views_by_group()
            if isinstance(host_view, DualHostKVCoordinator)
            else {0: host_view}
        )
        allocator = HostKVSnapshotArenaAllocator(
            host_views_provider=lambda: views,
            page_tokens=page_tokens,
            host_page_bytes_all_layers=host_page_bytes_all_layers,
            next_pseudo_sid=next_pseudo_sid,
        )
        return release_restart_orphans(
            shared_map, allocator, (), rank=rank, logger=logger
        )
    finally:
        region.close()


def release_records(
    store,
    owned_sequence_ids: Iterable[int],
    mirrored_sequence_ids: Iterable[int] = (),
    *,
    rank: int,
    where: str,
    logger=logging,
) -> int:
    """Eviction/completion: release owned records, drop mirrored ones.

    ``owned_sequence_ids`` are rows whose host KV this rank releases (the
    host-KV owner); their record pages go back to the Host pool here, in the
    same step as the KV chain, so eviction's benefit arithmetic
    (``kda_record_pages``) is truthful.  ``mirrored_sequence_ids`` are the
    G-1 followers' rows: rank-local bookkeeping only.  Returns the pages
    released.  A missing owned record raises by name inside the store -- a
    release seam that cannot find the record it accounted for is a bug.
    """

    if store is None:
        return 0
    released_ids = [int(sequence_id) for sequence_id in owned_sequence_ids]
    mirrored_ids = [int(sequence_id) for sequence_id in mirrored_sequence_ids]
    consume_fn = getattr(store, "consume_released_after_restore", None)
    if callable(consume_fn):
        if released_ids:
            released_ids = consume_fn(released_ids)
        if mirrored_ids:
            consume_fn(mirrored_ids)
    release_batch = getattr(store, "release_batch", None)
    if callable(release_batch):
        # One allocator release per KV group and one shared-map lock for the
        # whole eviction/completion step, validated before any mutation.
        released_pages = int(release_batch(released_ids)) if released_ids else 0
    else:
        released_pages = 0
        for sequence_id in released_ids:
            released_pages += store.release(sequence_id)
    dropped = 0
    for sequence_id in mirrored_ids:
        if store.drop_mirror(sequence_id):
            dropped += 1
    if released_ids or dropped:
        logger.info(
            "[KDA_RECORD] rank=%s %s: released %s record page(s) of %s "
            "sequence(s); dropped %s mirror(s)",
            rank,
            where,
            released_pages,
            len(released_ids),
            dropped,
        )
    return released_pages
