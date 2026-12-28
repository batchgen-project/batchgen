"""Responsibility: Apply broadcast page-boundary decisions on one decode rank.
Owns: Ordering of releases, host growth, GPU page extensions and loads.
Depends on: Decode context, injected KV operations, dispatch and completion I/O.
Out of scope: Choosing admissions and defining decode scheduling policy."""

from __future__ import annotations

# Declared contract, checked against this module's source by
# tests/worker/test_admission_module_contracts.py: what this module reads
# off the objects it is given, what it writes on them directly, what it
# writes on an object it reached THROUGH one of them, what it mutates in
# place, and the orderings it relies on. A change here that the source
# does not match, or a source change this does not cover, fails that test.
MODULE_CONTRACT = {
    "purpose": (
        "Carry out rank-0 broadcast page-boundary decisions on one worker rank: "
        "completion/eviction release, host growth, status application, GPU page "
        "extension and trim, on-hold, and async host-to-GPU KV load."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.worker.bounded_collective",
        "batchgen.contracts.decode_step",
        "batchgen.distributed.decode_dp_group",
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.kv_cache.dual_kv_cache_coordinator",
        "batchgen.ops.attention.mla.context_parallel",
        "batchgen.sequence.lifespan",
        "batchgen.sequence",
        "batchgen.worker.admission.boundary_planner",
        "batchgen.worker.admission.plan",
        "batchgen.worker.server_config",
        "batchgen.worker.deferred_readback",
        "batchgen.worker.indexing",
        "batchgen.worker.kda_lifecycle",
        "batchgen.worker.protocols",
        "batchgen.worker.sync",
    ),
    "reads": (
        "async_dma.clear_async_load_tensors",
        "async_dma.register_async_load",
        "async_dma.require_no_pending_async_load",
        "async_dma.update_async_load_task",
        "boundary_planner.plan",
        "completion.gather_completed_tokens",
        "completion.report_completion",
        "ctx.chunk_sizer",
        "ctx.core_engine",
        "ctx.facts",
        "ctx.gpu_resident",
        "ctx.lifecycle_observer",
        "ctx.sched",
        "ctx.sched.pool.get_sequence().PAGE_SIZE",
        "ctx.sched.pool.get_sequence().begin_eviction",
        "ctx.sched.pool.get_sequence().current_context_length",
        "ctx.sched.pool.get_sequence().decoded_length",
        "ctx.sched.pool.get_sequence().finish_and_release",
        "ctx.sched.pool.get_sequence().get_additional_gpu_pages_needed",
        "ctx.sched.pool.get_sequence().get_gpu_pages_for_initial_load",
        "ctx.sched.pool.get_sequence().get_reclaimable_gpu_pages",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().gpu_lookahead_pages",
        "ctx.sched.pool.get_sequence().gpu_pages_allocated",
        "ctx.sched.pool.get_sequence().grant_gpu_pages",
        "ctx.sched.pool.get_sequence().grow_host_kv",
        "ctx.sched.pool.get_sequence().host_pages_allocated",
        "ctx.sched.pool.get_sequence().host_token_capacity",
        "ctx.sched.pool.get_sequence().kv_token_budget",
        "ctx.sched.pool.get_sequence().log_event",
        "ctx.sched.pool.get_sequence().prompt_length",
        "ctx.sched.pool.get_sequence().reentry_decoded_baseline",
        "ctx.sched.pool.get_sequence().record_gpu_lookahead",
        "ctx.sched.pool.get_sequence().release_all_kv",
        "ctx.sched.pool.get_sequence().release_gpu_pages",
        "decisions.active_uuids",
        "decisions.completed_uuids",
        "decisions.extension_pages",
        "decisions.growth_feasible",
        "decisions.host_evicted_uuids",
        "decisions.host_growth_pages",
        "decisions.host_growth_uuids",
        "decisions.load_pages",
        "decisions.new_load_uuids",
        "decisions.onhold_uuids",
        "decisions.seqs_needing_extension",
        "decisions.trim_pages",
        "decode_state.advance_boundary_count",
        "decode_state.decode_tokens_unread",
        "global_seq_state.get",
        "gpu_manager.extend_pages_for_sequence",
        "gpu_manager.free_page_count_fast",
        "gpu_manager.export_sequence_page_counts",
        "gpu_manager.free_pages_for_sequences",
        "gpu_manager.get_flat_2d_page_pointers_for_sequences",
        "gpu_manager.get_load_skip_leading_pages",
        "gpu_manager.get_padded_3d_page_pointers_for_sequences",
        "gpu_manager.is_initialized",
        "gpu_manager.trim_sequence_pages",
        "lifecycle_observer.on_sequences_evicted",
        "lifecycle_observer.on_sequences_finished",
        "rank_sync.sync_decode_moe_rank_counts",
        "worker_view.grow_pages_for_sequences",
        "worker_view.release_sequence_pages",
        "worker_view.unregister_sequences",
    ),
    "writes": (
        "timing.extension_ms",
        "timing.load_alloc_ms",
        "timing.num_loaded",
        "timing.process_ms",
        "timing.total_completed_cumulative",
        "timing.total_ms",
    ),
    "writes_via_local": (
        "ctx.sched.pool.get_sequence().completion_delivered",
    ),
    "mutates": (),
    "orderings": (
        "releases precede acquisitions, because the pages an acquisition needs are the ones a release just freed.",
        "validate mandatory demand before granting lookahead; publish pending load capacity only at integration.",
        "the completion read precedes the releases and the completion send follows them, so a completed sequence's tokens are read while its pages still exist.",
        "the page table is rebuilt after every page set changes, once.",
        "with task upgrade enabled, a dual load registers its primary task and pointer bundle before auxiliary launch, then upgrades the task after both launches succeed.",
    ),
}

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch
import torch.distributed as dist

try:
    from batchgen.ops.attention.mla.context_parallel import local_page_delta, pages_on_rank
except ModuleNotFoundError:
    def pages_on_rank(num_pages, page_size, ownership, rank):
        if ownership is not None:
            raise ModuleNotFoundError(
                "context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
            )
        return int(num_pages)

    def local_page_delta(before_pages, after_pages, page_size, ownership, rank):
        if ownership is not None:
            raise ModuleNotFoundError(
                "context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
            )
        return int(after_pages) - int(before_pages)
from batchgen.contracts.decode_step import SequenceLifecycleObserver
from batchgen.sequence import SequenceStatus
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.admission.plan import (
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
    update_batch_status,
)
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_reduce,
    bounded_barrier,
    drain_cuda_stream_bounded,
    make_wait_probe,
)
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.protocols import (
    KVCapacityExecutorProtocol,
    KVPageBoundaryProtocol,
)
from batchgen.worker.server_config import BATCHGEN_CB_DEBUG
from batchgen.worker.sync import get_cpu_control_group


@dataclass
class DeferredAsyncLoad:
    """Prepared KV + KDA async H2D load deferred until after ``r`` and ``moe``.

    ``BoundaryExecutor.apply`` allocates GPU pages and builds CPU pointer
    tables, returning this handle so ``dispatch_page_boundary`` can enqueue
    stream-0 page-table (``r``) and MoE rank-count (``moe``) tiny H2D copies
    BEFORE launching GB-scale ``h2d_stream_`` + KDA DMA. Calling ``launch()``
    submits the H2D transfers, records ``timing.load_launch_ms``, and returns
    the concrete async task.
    """

    _is_deferred_async_load = True

    kv: Any
    ctx: Any
    worker_view: Any
    new_load_global: List[int]
    mode: str  # "dual" | "single_flat" | "single_3d"
    payload: Any
    timing: Any
    register_async_load: Optional[Callable[[Any, Any], None]] = None
    upgrade_async_load: Optional[Callable[[Any], None]] = None
    _launched_task: Any = None

    def launch(self):
        if self._launched_task is not None:
            return self._launched_task
        t_launch = time.perf_counter()
        if self.mode == "dual":
            if self.upgrade_async_load is not None and self.register_async_load is not None:
                task = self.kv._launch_dual_host_kv_load(
                    self.ctx, self.payload,
                    on_primary_launched=lambda pt: self.register_async_load(pt, self.payload),
                )
                self.upgrade_async_load(task)
            else:
                task = self.kv._launch_dual_host_kv_load(self.ctx, self.payload)
                if self.register_async_load is not None:
                    self.register_async_load(task, self.payload)
        elif self.mode == "single_flat":
            from batchgen.kv_cache.dual_host_kv_coordinator import (
                NoOpAsyncKVTask,
                invoke_flat_paged_kv_load,
            )
            active_counts = self.payload["active_page_counts"]
            if all(int(c) == 0 for c in active_counts.tolist()):
                task = NoOpAsyncKVTask(tensors=self.payload)
            else:
                task = invoke_flat_paged_kv_load(
                    self.worker_view,
                    sequence_ids=self.payload["sequence_tensor"],
                    active_page_counts=active_counts,
                    total_pages_per_seq=self.payload["total_pages_per_seq"],
                    k_device_ptrs=self.payload["k_ptrs"],
                    v_device_ptrs=self.payload["v_ptrs"],
                    tensors=self.payload,
                    host_page_offsets=self.payload.get("host_page_offsets"),
                )
        elif self.mode == "single_3d":
            task = self.worker_view.async_load_layer_paged_kv_to_device(
                sequence_ids=self.payload["sequence_tensor"],
                active_page_counts=self.payload["active_page_counts"],
                k_device_ptrs=self.payload["k_ptrs"],
                v_device_ptrs=self.payload["v_ptrs"],
            )
        else:
            raise ValueError(f"Unknown DeferredAsyncLoad mode: {self.mode!r}")

        if self.mode != "dual" and self.register_async_load is not None:
            self.register_async_load(task, self.payload)
        _pending_kda, _abort_kda = self.kv._begin_async_kda_restore(
            self.ctx, self.new_load_global
        )
        if _abort_kda is not None:
            from batchgen.kv_cache.dual_host_kv_coordinator import (
                DualAsyncKVTask,
                NoOpAsyncKVTask,
            )
            if isinstance(task, (DualAsyncKVTask, NoOpAsyncKVTask)):
                task.abort_kda_restore = _abort_kda
        self.timing.load_launch_ms = (time.perf_counter() - t_launch) * 1000
        self._launched_task = task
        return task

    def done(self) -> bool:
        if self._launched_task is None:
            return False
        return bool(self._launched_task.done())

    def wait(self) -> None:
        task = self.launch()
        if task is not None:
            task.wait()

    def result(self) -> None:
        self.wait()


@dataclass(frozen=True)
class CompletionIO:
    """The completion outlet the carry-out calls back into.

    ``gather_completed_tokens(completed_uuids)`` reads the decoded text of the
    completed sequences across ranks; ``report_completion(uuid, text)`` sends
    one completion. Both belong to the caller: they touch the request book and
    the response queue, which the decode context does not carry.
    The gather accepts optional ``deadline_check`` and ``shutdown_probe`` keywords.
    """

    gather_completed_tokens: Callable
    report_completion: Callable


def _index_request(ctx) -> IndexLookupRequest:
    return IndexLookupRequest(
        rank=ctx.facts.rank,
        local_to_uuid=ctx.sched.seq_table.local_to_uuid,
        uuid_to_local=ctx.sched.seq_table.uuid_to_local,
        global_batch=ctx.sched.pool,
    )


class BoundaryExecutor:
    """Stateless: everything it touches comes in through ``apply``."""

    def apply(
        self,
        ctx,
        completion: CompletionIO,
        decisions,
        decode_uuids: List[str],
        batch: List[int],
        gpu_manager,
        worker_view,
        global_seq_state,
        chunk_size: int,
        timing,
        boundary_start: float,
        t0: float,
        *,
        register_async_load: Optional[Callable[[object, object], None]] = None,
        upgrade_async_load: Optional[Callable[[object], None]] = None,
        async_dma: Optional[Any] = None,
        kv_capacity_engine: KVCapacityExecutorProtocol | None = None,
        lifecycle_observer: SequenceLifecycleObserver | None = None,
        deadline_check=None,
        shutdown_probe=None,
        kv_engine: KVCapacityExecutorProtocol | None = None,
    ):
        """Carry out the broadcast boundary decisions on this rank.

        Returns ``(decode_uuids, batch, new_async_task, new_load_uuids,
        new_load_local, new_load_global, no_decode_rows_left,
        async_load_tensors)``. When ``no_decode_rows_left`` is True the
        boundary ends here: no extension, on-hold or load ran.
        ``async_load_tensors`` is the pointer bundle of a load launched here,
        or None when no load was launched. Register the task and its pointers
        with the round owner at launch, before any further page-table work.
        With ``upgrade_async_load``, register the primary half before launching
        the auxiliary half, then replace the task with the completed pair.
        """
        probe = make_wait_probe(
            "boundary execution", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if probe is not None else {}
        kv = kv_engine if kv_engine is not None else kv_capacity_engine
        if kv is None:
            raise ValueError("BoundaryExecutor.apply requires kv_engine or kv_capacity_engine")
        if register_async_load is None and async_dma is not None:
            register_async_load = async_dma.register_async_load
            if upgrade_async_load is None:
                upgrade_async_load = async_dma.update_async_load_task
        async_load_tensors = None
        # ========== PHASE 4: EXECUTE DECISIONS LOCALLY ==========
        # All ranks execute the same decisions, but only operate on locally-owned sequences

        # A. Release completed sequences
        #
        # ORDERING FIX: _release_gpu_kv_pages and _release_host_kv_pages_for_batch
        # must run BEFORE _report_completion. Previously _report_completion ran
        # first, which pops seq.uuid from ctx.sched.seq_table.uuid_to_local on ALL ranks
        # (including the owner). The subsequent
        #     my_completed = [u for u in completed_uuids if u in ctx.sched.seq_table.uuid_to_local]
        # filter then always produced an EMPTY list on the owner — so the host
        # KV worker view never released its pages for completed sequences, and
        # the GPU KV manager never released its pages either. Host KV slowly
        # filled up across the test run, triggering excessive eviction cycles,
        # which amplified the cross-rank state drift that eventually crashed the
        # server at a collective timeout.
        completed_uuids = decisions.completed_uuids
        if completed_uuids:
            # The decode set BEFORE any status write of this boundary. The
            # completion release below rebuilds the GPU page table from it;
            # the boundary's own decode_uuids is NOT a substitute for this
            # live index (rows can be IN_DECODE without being in this call's
            # decode set), so the index is read first, ahead of every status
            # write, and the release derives its remaining rows from this
            # snapshot.
            in_decode_before = ctx.sched.pool.get_sequences_by_status(
                SequenceStatus.IN_DECODE
            )
            update_batch_status(ctx.sched.pool, ctx.facts.rank,
                completed_uuids, SequenceStatus.COMPLETED, StatusEdge.COMPLETION
            )
        # Every PLANNED status change applies here, at one point. The decision
        # partitions the decode set, so the three planned groups are disjoint
        # and each row moves IN_DECODE -> {COMPLETED, EVICTED, ON_HOLD} exactly
        # once (COMPLETED above goes through _update_batch_status because rows
        # the per-step sync already completed must be skipped). The carry-out
        # below (resource releases, scalar updates, event logs, collectives)
        # reads no sequence status, so it is unaffected by the rows' statuses
        # having already changed. On-hold rows are drawn by the planner from
        # the post-eviction decode set, so they cannot exist when the
        # no-decode-rows-left early return below is taken; applying ON_HOLD
        # here is therefore equivalent to the old write point after that
        # return. Only the extension-failure amendment below may change a
        # status after this point, and the IN_DECODE snapshot above is
        # deliberately taken before any of these writes.
        if decisions.host_evicted_uuids:
            apply_or_raise(ctx.sched.pool, TransitionPlan(
                StatusEdge.BOUNDARY,
                tuple(
                    Transition(uuid, SequenceStatus.EVICTED)
                    for uuid in decisions.host_evicted_uuids
                ),
            ))
        if decisions.onhold_uuids:
            apply_or_raise(ctx.sched.pool, TransitionPlan(
                StatusEdge.BOUNDARY,
                tuple(
                    Transition(uuid, SequenceStatus.ON_HOLD)
                    for uuid in decisions.onhold_uuids
                ),
            ))
        if completed_uuids:
            # Gather decoded tokens from owning ranks before reporting
            gathered_texts = completion.gather_completed_tokens(completed_uuids, **wait_kwargs)

            # Release resources on owners BEFORE popping local_map entries via
            # _report_completion (see ordering fix note above).
            my_completed = [u for u in completed_uuids if u in ctx.sched.seq_table.uuid_to_local]
            if my_completed:
                # Only release GPU pages for seqs that were actually GPU-allocated.
                # See note at the matching site (~line 5435) — zero-tok-EOS
                # prefill completions are in _uuid_to_local_map but never
                # registered with the GPU paged manager.
                gpu_allocated = [u for u in my_completed if u in ctx.gpu_resident]
                if gpu_allocated:
                    kv._release_gpu_kv_pages(ctx, IndexManager.get_local_indices_for_uuids(_index_request(ctx), gpu_allocated))
                # The remaining decode rows are the pre-write IN_DECODE
                # snapshot minus the completed rows: exactly what a live
                # status read returned when only the completion update had
                # been applied (that update moves only completed rows out of
                # IN_DECODE). Rows this decision evicts or puts on hold are
                # still in it — their statuses changed at the single point
                # above, but their resources are released later in this
                # boundary.
                completed_set = set(completed_uuids)
                kv._release_host_kv_pages_for_batch(
                    ctx,
                    my_completed,
                    remaining_decode_uuids=[
                        u for u in in_decode_before if u not in completed_set
                    ],
                    rebuild_page_table=False,
                )

            # All-ranks: zero scalar counters so downstream reads (e.g.
            # migration planning iterating all sequences) never see a stale
            # non-zero page count for completed sequences.
            for uuid in completed_uuids:
                seq = ctx.sched.pool.get_sequence(uuid)
                if seq is not None:
                    seq.completion_delivered = bool(global_seq_state.get(uuid, {}).get("completion_delivered", False))
                    seq.finish_and_release()
                    ctx.gpu_resident.drop(uuid)

            if lifecycle_observer is not None and my_completed:
                lifecycle_observer.on_sequences_finished(
                    [ctx.sched.pool.get_sequence(u).global_idx for u in my_completed]
                )

            # Report completions (this is what pops local_map on the owner).
            # Must run LAST so the _release_*_pages calls above see the
            # correct local_map state.
            for uuid in completed_uuids:
                completion.report_completion(uuid, gathered_text=gathered_texts.get(uuid))
            # Report completions to adaptive chunk sizer
            if ctx.chunk_sizer is not None:
                for uuid in completed_uuids:
                    state = global_seq_state.get(uuid)
                    if state:
                        ctx.chunk_sizer.report_completion(state['decoded_length'])
            # Log completion details for diagnostics
            if ctx.facts.rank == 0 and BATCHGEN_CB_DEBUG:
                for uuid in completed_uuids:
                    seq = ctx.sched.pool.get_sequence(uuid)
                    state = global_seq_state.get(uuid, {})
                    was_evicted = getattr(seq, 'total_decoded_before_eviction', 0) > 0
                    logging.debug(
                        f"[COMPLETION] seq={uuid[:8]} "
                        f"decoded={state.get('decoded_length', 0)} "
                        f"prompt={getattr(seq, 'original_prompt_length', seq.prompt_length)} "
                        f"was_evicted={was_evicted} "
                        f"host_pages={state.get('host_pages_allocated', 0)}"
                    )

        decode_uuids = decisions.active_uuids
        batch = IndexManager.get_local_indices_for_uuids(_index_request(ctx), decode_uuids)

        # B. Host KV eviction
        #
        # SYNC MODEL: Mutations here must keep every rank consistent without
        # requiring a follow-up _sync_sequence_metadata call. The trajectory book
        # is the token source of truth and remains resident across KV eviction;
        # only scalar metadata — prompt_length, current_context_length,
        # total_decoded_before_eviction, host/gpu page counters, status — is
        # updated on ALL ranks deterministically, using values already
        # synchronized in Phase 1/2 of this same boundary call.
        #
        # For re-entry length: new_reentry_len = seq.prompt_length +
        # seq.decoded_length. At Phase 4.C time, both operands are consistent
        # across ranks because Phase 2 synced them from the owner.
        host_evicted_uuids = decisions.host_evicted_uuids
        if host_evicted_uuids:
            # Release on-device/host KV resources. The unified trajectory stays
            # bound to the sequence, so no prompt or decoded-token copy is made.
            my_evicted = [u for u in host_evicted_uuids if u in ctx.sched.seq_table.uuid_to_local]
            if my_evicted:
                # Host-eviction usually targets seqs already in DECODE (so they
                # have GPU pages), but defensively intersect with the source-of-
                # truth set in case an EVICTED seq never reached decode.
                gpu_allocated = [u for u in my_evicted if u in ctx.gpu_resident]
                if gpu_allocated:
                    kv._release_gpu_kv_pages(ctx, IndexManager.get_local_indices_for_uuids(_index_request(ctx), gpu_allocated))
                if BATCHGEN_CB_DEBUG:
                    from batchgen.worker.admission.boundary_planner import (
                        _trajectory_slot,
                    )
                    for uuid in my_evicted:
                        seq = ctx.sched.pool.get_sequence(uuid)
                        logging.debug(
                            f"[HOST_KV_EVICT_DETAIL] seq={uuid[:8]} "
                            f"decoded={seq.decoded_length} "
                            f"host_pages={seq.host_pages_allocated} "
                            f"trajectory_tokens={ctx.sched.trajectories.trajectory_book.metadata(_trajectory_slot(ctx, seq)).token_length}"
                        )
                # Host KV is ONE per-node SHARED shm region keyed by global_idx, so
                # release/unregister must fire EXACTLY once per sequence. Under G>1
                # all G ranks of a group hold the evicted uuid, so releasing on every
                # rank double-frees: the first releaser tombstones the entry and the
                # rest raise "Sequence ID ... not found during release". Filter to the
                # group leader (_owns_host_kv), matching the validated release path in
                # _release_host_kv_pages_for_batch. The all-ranks scalar-metadata loop
                # below iterates host_evicted_uuids and is deliberately NOT filtered.
                evicted_global_ids = [
                    ctx.sched.pool.get_sequence(u).global_idx for u in my_evicted
                    if ctx.facts.rank_ctx.owns_host_kv(ctx.sched.pool.get_sequence(u))
                ]
                # A follower of the group holds the leader's page table MIRRORED in
                # its own view plus a mirrored prefix state, and the re-entry of
                # this row registers the same global_idx again, so those rank-local
                # records must go as well. unregister_sequences edits only the
                # view's own HostKVPageTable — the shared pages are freed exactly
                # once, by the leader above. Always empty at G==1.
                mirrored_global_ids = [
                    ctx.sched.pool.get_sequence(u).global_idx for u in my_evicted
                    if not ctx.facts.rank_ctx.owns_host_kv(ctx.sched.pool.get_sequence(u))
                ]
                if worker_view is not None:
                    # The worker-owned view is a DualHostKVCoordinator for DSA and
                    # mirrors both page tables transactionally.  Calling the auxiliary
                    # view again here would double-release its pages and leave the two
                    # allocators out of sync.
                    worker_view.release_sequence_pages(evicted_global_ids)
                    worker_view.unregister_sequences(evicted_global_ids)
                    kv._release_prefix_cache_attachments(
                        ctx,
                        evicted_global_ids
                    )
                    if mirrored_global_ids:
                        for view in kv._host_views_by_group(ctx).values():
                            view.unregister_sequences(mirrored_global_ids)
                        kv._release_prefix_cache_attachments(ctx, mirrored_global_ids)
                    # Eviction releases the row's per-sequence KDA
                    # record pages together with its KV chain -- which is
                    # exactly the ``kda_record_pages`` benefit the eviction
                    # formula counted when it picked this victim. The
                    # follower ranks drop their adopted mirrors.
                    from batchgen.worker import kda_lifecycle
                    kda_lifecycle.release_records(
                        ctx.sched.trajectories.kda_record_store,
                        evicted_global_ids,
                        mirrored_global_ids,
                        rank=ctx.facts.rank,
                        where="host growth eviction",
                    )

            # All-ranks: update scalar metadata deterministically. The retained
            # trajectory length is original_prompt_length + decoded_length; the
            # effective prompt for the next prefill is the previous effective prompt
            # plus only the newly generated suffix from this KV residency cycle.
            for uuid in host_evicted_uuids:
                seq = ctx.sched.pool.get_sequence(uuid)
                baseline = seq.reentry_decoded_baseline
                new_decoded_count = max(0, seq.decoded_length - baseline)
                new_reentry_len = seq.prompt_length + new_decoded_count
                seq.begin_eviction(new_reentry_len)
                if ctx.sched.trajectories.trajectory_book is not None and ctx.sched.trajectories.trajectory_book.has_sequence(uuid):
                    slot = ctx.sched.trajectories.trajectory_book.slot_for(uuid)
                    # Record the replayed prompt boundary at eviction time. Re-entry
                    # calls this idempotently, so migration while ON_HOLD carries a
                    # ledger consistent with the scalar prompt length.
                    ctx.sched.trajectories.trajectory_book.begin_reentry_turn(
                        slot, prompt_length=new_reentry_len
                    )
                saved = new_reentry_len
                seq.log_event(SeqEvent.EVICTED, ctx.facts.rank,
                    f"saved_tokens={saved}, decoded={seq.decoded_length}, "
                    f"new_this_cycle={new_decoded_count}")
                seq.release_all_kv()
                ctx.gpu_resident.drop(uuid)
                # Destroy the head-sharded KDA state the comment below relies
                # on. Host eviction frees the sequence's pages but reached the
                # group drop without releasing its state item, so the slot
                # stayed charged to a sequence that no longer has a group: the
                # pool leaked a slot per eviction, and a re-entry re-grouped
                # onto another group found its stale state on the old one.
                # Released only by the ranks holding the row, exactly like the
                # completion path, because the item is per rank.
                if uuid in ctx.sched.seq_table.uuid_to_local:
                    kv._release_kda_state_slots(ctx, [int(seq.global_idx)])
                # M2b (d): eviction destroys the head-sharded KDA state on the
                # group's ranks, so drop the decode DP-group. A re-prefilled
                # sequence must re-group fresh — otherwise _assign_decode_dp_groups
                # treats the stale non-None group id as a preserved re-entry and
                # skips it, stranding the sequence with no live state. The group
                # is remembered: the decoded suffix lives only in that group's
                # node's trajectory book, so re-grouping must land on it. No-op
                # for G==1 (the field is always None on the validated pure-DP path).
                from batchgen.distributed.decode_dp_group import (
                    evict_from_decode_dp_group,
                )
                evict_from_decode_dp_group(seq)
            # None of the per-sequence steps above reads a status; the rows'
            # EVICTED transition was applied at the single planned point above.

            if lifecycle_observer is not None and my_evicted:
                lifecycle_observer.on_sequences_evicted(
                    [ctx.sched.pool.get_sequence(u).global_idx for u in my_evicted]
                )
            evicted_set = set(host_evicted_uuids)
            decode_uuids = [u for u in decode_uuids if u not in evicted_set]
            batch = IndexManager.get_local_indices_for_uuids(_index_request(ctx), decode_uuids)

            if ctx.facts.rank == 0:
                logging.info(
                    f"[HOST_KV_EVICT] Evicted {len(host_evicted_uuids)} sequences"
                )

        # The host pool is shared by every rank on a node, but each rank
        # released only its own completed/evicted rows above, while rank 0's
        # plan already counts all of those pages as free. No rank may acquire
        # host pages (growth below, or prefill after an early return) until
        # every rank has finished releasing; otherwise a fast rank sees the
        # pre-release free count and AcquirePages fails. All conditions come
        # from the broadcast decisions, so every rank takes the same branch.
        if ctx.facts.world_size > 1 and (
            decisions.completed_uuids
            or decisions.host_evicted_uuids
            or (decisions.growth_feasible and decisions.host_growth_uuids)
        ):
            from batchgen.worker.sync import get_cpu_control_group

            _release_barrier_group = get_cpu_control_group(
                ctx.facts.world_size, dist_mod=dist
            )
            if probe is None:
                if _release_barrier_group is not None:
                    dist.barrier(group=_release_barrier_group)
                else:
                    dist.barrier()
            elif not bounded_barrier(
                device="cpu" if _release_barrier_group is not None else ctx.facts.device,
                probe=probe,
                group=_release_barrier_group,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary release barrier")

        # C. Host KV growth. This intentionally runs after completed/evicted
        # host pages have been released so worker_view free pages match the
        # growth-debt-aware plan computed on rank 0.
        if decisions.growth_feasible and decisions.host_growth_uuids:
            host_grow_requests = []
            growth_entries = []
            for uuid, growth_pages in zip(decisions.host_growth_uuids, decisions.host_growth_pages):
                seq = ctx.sched.pool.get_sequence(uuid)
                growth_entries.append((uuid, growth_pages, seq))
                # Host KV is one shared region per node.  G>1 ranks replicate
                # GPU/KDA state, but only the host-KV owner may mutate its page table.
                if ctx.facts.rank_ctx.owns_host_kv(seq):
                    host_grow_requests.append((seq.global_idx, growth_pages))

            # The growth plan counted each node's reclaimable retained prefix
            # pages as supply; release the part free pages do not cover now,
            # after every rank's releases and before the fresh preflight.
            # Gated on the rank-uniform prefix-cache config so every rank
            # reaches the reclaim's collectives.
            if ctx.facts.enable_prefix_cache:
                kv._reclaim_host_prefix_pages_for_growth(
                    ctx,
                    growth_entries, worker_view,
                    **wait_kwargs,
                )

            # The rank-0 planner's stats are an admission snapshot.  Recheck the
            # node-shared allocator after all releases have completed and before any
            # owner mutates it.  This mirrors GPU-KV admission and prevents one rank
            # from consuming pages on a stale free-page estimate.
            if not kv._collective_host_kv_growth_capacity_ok(
                ctx,
                host_grow_requests, worker_view,
                **wait_kwargs,
            ):
                raise RuntimeError(
                    "[SCHED_INVARIANT] host-KV boundary growth rejected by fresh "
                    "collective capacity preflight"
                )

            local_growth_success = True
            if host_grow_requests:
                try:
                    if worker_view is None:
                        raise RuntimeError("host-KV worker view is unavailable")
                    worker_view.grow_pages_for_sequences(host_grow_requests)
                except Exception:
                    local_growth_success = False
                    logging.exception(
                        "Rank %s: host-KV boundary growth failed after collective preflight",
                        ctx.facts.rank,
                    )

            if ctx.facts.world_size > 1:
                from batchgen.worker.sync import get_cpu_control_group

                _growth_group = get_cpu_control_group(ctx.facts.world_size, dist_mod=dist)
                if _growth_group is not None:
                    growth_success = torch.tensor(
                        [1 if local_growth_success else 0],
                        dtype=torch.int32,
                    )
                    if probe is None:
                        dist.all_reduce(
                            growth_success, op=dist.ReduceOp.MIN, group=_growth_group
                        )
                    elif not bounded_all_reduce(
                        growth_success,
                        op=dist.ReduceOp.MIN,
                        probe=probe,
                        group=_growth_group,
                    ):
                        raise BoundedCollectiveShutdown("cohort shutdown during boundary growth consensus")
                else:
                    if probe is not None and str(ctx.facts.device).startswith("cuda"):
                        if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                            raise BoundedCollectiveShutdown("cohort shutdown before boundary growth consensus")
                    growth_success = torch.tensor(
                        [1 if local_growth_success else 0],
                        dtype=torch.int32,
                        device=ctx.facts.device,
                    )
                    if probe is None:
                        dist.all_reduce(growth_success, op=dist.ReduceOp.MIN)
                    elif not bounded_all_reduce(growth_success, op=dist.ReduceOp.MIN, probe=probe):
                        raise BoundedCollectiveShutdown("cohort shutdown during boundary growth consensus")
                all_growth_success = bool(int(growth_success.item()))
            else:
                all_growth_success = local_growth_success
            if not all_growth_success:
                raise RuntimeError(
                    "[SCHED_INVARIANT] host-KV boundary growth failed on at least "
                    "one rank after collective preflight; worker state is not safe to continue"
                )

            # Commit scalar metadata only after every owner allocator call has
            # succeeded.  A failed growth therefore cannot leave a sequence claiming
            # pages that were never appended to its host chain.
            for uuid, growth_pages, seq in growth_entries:
                seq.grow_host_kv(growth_pages)

            if host_grow_requests:
                if ctx.facts.rank == 0:
                    logging.debug(
                        f"[HOST_KV_GROWTH] Grew {len(host_grow_requests)} sequences, "
                        f"chunk_size={chunk_size}"
                    )
                if ctx.facts.rank == 0 and BATCHGEN_CB_DEBUG:
                    for uuid, growth_pages in zip(decisions.host_growth_uuids, decisions.host_growth_pages):
                        if uuid in ctx.sched.seq_table.uuid_to_local:
                            seq = ctx.sched.pool.get_sequence(uuid)
                            old_cap = seq.host_token_capacity - growth_pages * seq.PAGE_SIZE
                            runway = seq.host_token_capacity - seq.current_context_length
                            logging.debug(
                                f"[HOST_KV_GROWTH_DETAIL] seq={uuid[:8]} "
                                f"old_cap={old_cap} new_cap={seq.host_token_capacity} "
                                f"runway={runway} pages={growth_pages}"
                            )

            # Every rank reads and writes host KV through its OWN worker-view
            # page table, so a follower whose leader just extended the shared
            # chain still holds the pre-growth table and would append the next
            # token past its last known page. Re-mirror the grown rows (page
            # tables only — the prefix attachment stays the leader's). Reached
            # by every rank under the broadcast growth condition, so the
            # gather inside stays aligned; no-op for G==1.
            kv._mirror_group_host_page_tables(
                ctx,
                [u for u in decisions.host_growth_uuids if u in ctx.sched.seq_table.uuid_to_local],
                **wait_kwargs,
            )

        timing.process_ms = (time.perf_counter() - t0) * 1000

        # Calculate completed count BEFORE early return to ensure final iteration reports correctly
        timing.total_completed_cumulative = len(ctx.sched.pool.get_sequences_by_status(SequenceStatus.COMPLETED))

        if (set(decisions.new_load_uuids) != decisions.load_pages.keys()
                or len(decisions.new_load_uuids) != len(decisions.load_pages)
                or decisions.load_pages.keys() & set(decode_uuids)):
            raise RuntimeError("[SCHED_INVARIANT] invalid GPU load membership")
        if not decode_uuids and not decisions.new_load_uuids:
            timing.total_ms = (time.perf_counter() - boundary_start) * 1000
            return decode_uuids, batch, None, [], [], [], True, None

        # D. GPU page extension / on-hold (using rank-0 decisions)
        t0 = time.perf_counter()
        onhold_uuids = decisions.onhold_uuids
        onhold_set = set(onhold_uuids)

        if onhold_uuids:
            # Owner-only: actually free GPU KV pages for locally-held sequences.
            my_onhold = [u for u in onhold_uuids if u in ctx.sched.seq_table.uuid_to_local]
            if my_onhold:
                local_indices = IndexManager.get_local_indices_for_uuids(_index_request(ctx), my_onhold)
                global_ids = IndexManager.local_indices_to_global_seq_ids(_index_request(ctx), local_indices)
                if global_ids and gpu_manager:
                    gpu_manager.free_pages_for_sequences(global_ids)
                for uuid in my_onhold:
                    ctx.gpu_resident.drop(uuid)

            # All-ranks: scalar metadata must be kept consistent. Non-owners
            # MUST also zero gpu_pages_allocated; otherwise their stale value
            # leaks into subsequent decision-making (e.g. migration planning
            # that iterates over all sequences). This was previously in the
            # my_onhold owner-only branch, creating a cross-rank desync window.
            for uuid in onhold_uuids:
                seq = ctx.sched.pool.get_sequence(uuid)
                seq.release_gpu_pages()
                seq.log_event(SeqEvent.ON_HOLD, ctx.facts.rank, "trigger=boundary")
            # The rows' ON_HOLD transition was applied at the single planned
            # point above; only their resources are released here.

            if lifecycle_observer is not None and my_onhold:
                lifecycle_observer.on_sequences_evicted(
                    [ctx.sched.pool.get_sequence(u).global_idx for u in my_onhold]
                )
            decode_uuids = [u for u in decode_uuids if u not in onhold_set]
            batch = IndexManager.get_local_indices_for_uuids(_index_request(ctx), decode_uuids)

            if BATCHGEN_CB_DEBUG:
                logging.info(
                    f"Rank {ctx.facts.rank}: After on-hold: batch_size={len(batch)}, "
                    f"num_onhold={len(onhold_uuids)}, my_onhold={len(my_onhold)}"
                )

        # A previous boundary may have reserved private pages which are
        # still unused. Give them back before the acquisitions they fund.
        limits = dict(
            max_step_tokens=ctx.facts.max_step_tokens,
            crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
        )
        survivors = set(decode_uuids)
        if (not survivors.issuperset(decisions.trim_pages)
                or not survivors.issuperset(decisions.extension_pages)
                or decisions.trim_pages.keys() & decisions.extension_pages.keys()):
            raise RuntimeError("[SCHED_INVARIANT] invalid GPU extension or trim membership")
        if decisions.trim_pages:
            trim_ok = True
            try:
                for uuid, count in decisions.trim_pages.items():
                    if uuid not in ctx.sched.seq_table.uuid_to_local:
                        continue
                    seq = ctx.sched.pool.get_sequence(uuid)
                    unused = seq.get_reclaimable_gpu_pages(**limits)
                    if type(count) is not int or not 0 < count <= unused:
                        raise ValueError(f"invalid GPU trim for {uuid}: {count}, unused={unused}")
                    gpu_manager.trim_sequence_pages(seq.global_idx, count)
                    seq.grant_gpu_pages(seq.gpu_pages_allocated - count, initial=False)
                    seq.record_gpu_lookahead(unused - count)
            except Exception:
                logging.exception("Rank %s: failed to return GPU lookahead", ctx.facts.rank)
                trim_ok = False
            if not kv._collective_gpu_kv_allocation_preflight(
                ctx, int(not trim_ok), 0, **wait_kwargs,
            ):
                raise RuntimeError("[SCHED_INVARIANT] collective GPU tail release failed")

        # Only rows with mandatory shortfalls need ON_HOLD if an allocator
        # fails. Optional-only extensions can be undone without losing KV.
        seqs_needing_extension = decisions.seqs_needing_extension
        remaining_needing_ext = [u for u in seqs_needing_extension if u not in onhold_set]
        my_remaining_ext = [u for u in remaining_needing_ext if u in ctx.sched.seq_table.uuid_to_local]
        pages_by_uuid = {
            u: pages for u, pages in decisions.extension_pages.items()
            if u in ctx.sched.seq_table.uuid_to_local
        }
        mandatory_set = set(remaining_needing_ext)
        if not mandatory_set.issubset(decisions.extension_pages):
            raise RuntimeError("[SCHED_INVARIANT] invalid GPU extension membership")
        optional_before = {}
        extension_preflight_ok = True
        extension_error = None
        if decisions.extension_pages:
            try:
                _own = getattr(gpu_manager, "kv_ownership", None)
                _own_rank = getattr(gpu_manager, "kv_ownership_rank", None) or 0
                mandatory_pages = 0
                for uuid, pages in pages_by_uuid.items():
                    seq = ctx.sched.pool.get_sequence(uuid)
                    mandatory = seq.get_additional_gpu_pages_needed(**limits)
                    if (type(pages) is not int or pages < max(1, mandatory)
                            or (mandatory > 0) != (uuid in mandatory_set)
                            or (seq.gpu_pages_allocated + pages - 1) * ctx.facts.page_size >= seq.kv_token_budget):
                        raise ValueError(f"invalid GPU extension for {uuid}: {pages}, need {mandatory}")
                    mandatory_pages += (
                        local_page_delta(
                            seq.gpu_pages_allocated,
                            seq.gpu_pages_allocated + mandatory,
                            ctx.facts.page_size, _own, _own_rank,
                        )
                        if _own is not None else mandatory
                    )
                    if not mandatory:
                        optional_before[uuid] = (seq.gpu_pages_allocated, seq.gpu_lookahead_pages)
                load_reservation = sum(
                    pages_on_rank(pages, ctx.facts.page_size, _own, _own_rank)
                    if _own is not None else pages
                    for uuid, pages in decisions.load_pages.items()
                    if uuid in ctx.sched.seq_table.uuid_to_local
                )
                local_extension_pages = sum(pages_by_uuid.values()) + load_reservation
                local_extension_free = (
                    gpu_manager.free_page_count_fast()
                    if gpu_manager is not None and gpu_manager.is_initialized else 0
                )
                if mandatory_pages <= local_extension_free < local_extension_pages:
                    raise RuntimeError("capacity changed before granting GPU lookahead or loads")
            except Exception as exc:
                logging.exception("Rank %s: boundary extension snapshot failed", ctx.facts.rank)
                extension_error = f"boundary extension snapshot failed: {type(exc).__name__}: {exc}"
                local_extension_pages = local_extension_free = 0
            extension_preflight_ok = kv._collective_gpu_kv_allocation_preflight(
                ctx, local_extension_pages, local_extension_free,
                invariant_error=extension_error, **wait_kwargs,
            )

        local_extension_success = extension_preflight_ok
        if extension_preflight_ok and pages_by_uuid:
            try:
                local_extension_success = kv._extend_gpu_kv_allocation(ctx, pages_by_uuid)
            except Exception as exc:
                logging.exception("Rank %s: invalid GPU-KV extension", ctx.facts.rank)
                extension_error = f"GPU-KV extension failed: {type(exc).__name__}: {exc}"
                local_extension_success = False
        if decisions.extension_pages and extension_preflight_ok:
            # An allocator can still reject a request after the stats check. Make
            # that failure global before any rank updates status or proceeds to
            # loading.  Peers that extended successfully release the sequence's
            # full allocation below; this rolls back both the old and new pages
            # before the sequence is moved to ON_HOLD.
            local_extension_success = kv._collective_gpu_kv_allocation_preflight(
                ctx,
                0 if local_extension_success else 1,
                1 if local_extension_success else 0,
                invariant_error=extension_error, **wait_kwargs,
            )

        if not local_extension_success:
            for uuid, (previous, lookahead) in optional_before.items():
                seq = ctx.sched.pool.get_sequence(uuid)
                if seq.gpu_pages_allocated > previous:
                    gpu_manager.trim_sequence_pages(seq.global_idx, seq.gpu_pages_allocated - previous)
                    seq.grant_gpu_pages(previous, initial=False)
                    seq.record_gpu_lookahead(lookahead)
            if not remaining_needing_ext:
                raise RuntimeError("[SCHED_INVARIANT] collective GPU lookahead allocation failed")
            if my_remaining_ext:
                # Extension failed — put failed sequences ON_HOLD to prevent
                # cache_seqlens from exceeding gpu_pages_allocated × PAGE_SIZE,
                # which would cause FlashAttention to read -1 sentinel page
                # indices and trigger CUDA illegal memory access.
                logging.warning(
                    f"Rank {ctx.facts.rank}: GPU page extension FAILED for "
                    f"{len(my_remaining_ext)} sequences at boundary — "
                    f"moving to ON_HOLD to prevent illegal memory access"
                )
                # Owner: release GPU pages
                ext_failed_local = IndexManager.get_local_indices_for_uuids(_index_request(ctx), my_remaining_ext)
                ext_failed_global = IndexManager.local_indices_to_global_seq_ids(_index_request(ctx), ext_failed_local)
                if ext_failed_global and gpu_manager is not None:
                    gpu_manager.free_pages_for_sequences(ext_failed_global)
                for uuid in my_remaining_ext:
                    ctx.gpu_resident.drop(uuid)

            # All ranks: zero scalars and update status for ALL failed seqs
            # (remaining_needing_ext is the globally-consistent list).
            ext_failed_set = set(remaining_needing_ext)
            for uuid in remaining_needing_ext:
                seq = ctx.sched.pool.get_sequence(uuid)
                seq.release_gpu_pages()
                seq.log_event(SeqEvent.ON_HOLD, ctx.facts.rank, "trigger=extension_failed")
            apply_or_raise(ctx.sched.pool, TransitionPlan(
                StatusEdge.BOUNDARY,
                tuple(
                    Transition(uuid, SequenceStatus.ON_HOLD)
                    for uuid in remaining_needing_ext
                ),
            ))

            if lifecycle_observer is not None and my_remaining_ext:
                lifecycle_observer.on_sequences_evicted(
                    [ctx.sched.pool.get_sequence(u).global_idx for u in my_remaining_ext]
                )
            decode_uuids = [u for u in decode_uuids if u not in ext_failed_set]
            batch = IndexManager.get_local_indices_for_uuids(_index_request(ctx), decode_uuids)

        timing.extension_ms = (time.perf_counter() - t0) * 1000

        # E. Async load (using rank-0 decisions)
        t0 = time.perf_counter()
        new_async_task = None
        new_load_uuids = decisions.new_load_uuids
        new_load_local = []
        new_load_global = []

        if new_load_uuids:
            # Pure DP loads on one assigned rank.  TP decode replicates the GPU
            # KV on every member of the sequence's serve-group, so every group
            # rank must allocate and launch its own local host->GPU load.
            my_new_uuids = [
                u for u in new_load_uuids
                if ctx.facts.rank_ctx.owns_sequence(ctx.sched.pool.get_sequence(u))
            ]
            try:
                new_load_local = IndexManager.get_local_indices_for_uuids(_index_request(ctx), my_new_uuids)
                _own = getattr(gpu_manager, "kv_ownership", None)
                _own_rank = getattr(gpu_manager, "kv_ownership_rank", None) or 0
                load_grants = []
                for local_idx in new_load_local:
                    uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
                    seq = ctx.sched.pool.get_sequence(uuid)
                    mandatory = seq.get_gpu_pages_for_initial_load(**limits)
                    pages = decisions.load_pages[uuid]
                    if (type(pages) is not int or pages < mandatory
                            or (pages - 1) * ctx.facts.page_size >= seq.kv_token_budget):
                        raise ValueError(f"invalid GPU load for {uuid}: {pages}, need {mandatory}")
                    load_grants.append((seq, mandatory, pages))
                local_load_pages = sum(
                    pages_on_rank(pages, ctx.facts.page_size, _own, _own_rank)
                    if _own is not None else pages
                    for _, _, pages in load_grants
                )
                local_load_free = (
                    gpu_manager.free_page_count_fast()
                    if gpu_manager is not None and gpu_manager.is_initialized else 0
                )
            except Exception as exc:
                logging.exception("Rank %s: boundary load snapshot failed", ctx.facts.rank)
                # The failed rank still joins the preflight so peers cannot
                # advance into allocation while this rank raises.
                kv._collective_gpu_kv_allocation_preflight(ctx, 1, 0, **wait_kwargs)
                raise RuntimeError(
                    f"[SCHED_INVARIANT] boundary load snapshot failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            load_preflight_ok = kv._collective_gpu_kv_allocation_preflight(
                ctx,
                local_load_pages, local_load_free,
                **wait_kwargs,
            )
            if not load_preflight_ok:
                raise RuntimeError(
                    f"Rank {ctx.facts.rank}: collective GPU KV load preflight failed for "
                    f"{len(new_load_uuids)} globally selected sequences; "
                    "boundary capacity changed before allocation"
                )

            local_load_success = True
            allocated = False
            if new_load_local:
                new_load_global = IndexManager.local_indices_to_global_seq_ids(_index_request(ctx), new_load_local)
                # Only the mandatory reservation has host identities. Extra
                # writable pages are private and need no host data copied.
                tokens = [mandatory * ctx.facts.page_size for _, mandatory, _ in load_grants]
                try:
                    kv._allocate_gpu_pages_with_host_identity(
                        ctx,
                        gpu_manager, new_load_global, tokens
                    )
                    allocated = True
                    for seq, mandatory, pages in load_grants:
                        if pages > mandatory:
                            added = gpu_manager.extend_pages_for_sequence(
                                seq.global_idx, pages * ctx.facts.page_size
                            )
                            if added != pages - mandatory:
                                raise RuntimeError("GPU load lookahead allocation mismatch")
                except Exception:
                    # Convert allocator failures into the same collective result
                    # before any rank launches an async host-KV copy.
                    logging.exception(
                        "Rank %s: GPU-KV load allocation raised after collective preflight",
                        ctx.facts.rank,
                    )
                    local_load_success = False

            load_success = kv._collective_gpu_kv_allocation_preflight(
                ctx,
                0 if local_load_success else 1,
                1 if local_load_success else 0,
                **wait_kwargs,
            )
            if not load_success:
                if allocated:
                    gpu_manager.free_pages_for_sequences(new_load_global)
                raise RuntimeError(
                    "[SCHED_INVARIANT] collective GPU-KV load allocation failed "
                    f"for {len(new_load_uuids)} globally selected sequences"
                )

            if new_load_local:
                copy_counts = None
                for seq, mandatory, pages in load_grants:
                    seq.record_gpu_lookahead(pages - mandatory)
                if any(pages > mandatory for _, mandatory, pages in load_grants):
                    copy_counts = torch.tensor(
                        [mandatory for _, mandatory, _ in load_grants],
                        dtype=torch.int32, device="cpu",
                    )
                timing.load_alloc_ms = (time.perf_counter() - t0) * 1000

                if worker_view is not None:
                    existing_global_ids = IndexManager.local_indices_to_global_seq_ids(_index_request(ctx), batch)
                    from batchgen.kv_cache.dual_kv_cache_coordinator import (
                        DualKVCacheCoordinator,
                    )
                    if isinstance(gpu_manager, DualKVCacheCoordinator):
                        pointers = kv._prepare_dual_kv_load_pointers(
                            ctx,
                            gpu_manager, new_load_global, existing_global_ids
                        )
                        if copy_counts is not None:
                            p_cap = (
                                torch.clamp(
                                    copy_counts - pointers.primary_host_page_offsets.to(copy_counts.dtype),
                                    min=0,
                                )
                                if pointers.primary_host_page_offsets is not None
                                else copy_counts
                            )
                            a_cap = (
                                torch.clamp(
                                    copy_counts - pointers.aux_host_page_offsets.to(copy_counts.dtype),
                                    min=0,
                                )
                                if pointers.aux_host_page_offsets is not None
                                else copy_counts
                            )
                            pointers.primary_page_counts = torch.minimum(
                                pointers.primary_page_counts,
                                p_cap.to(pointers.primary_page_counts.dtype),
                            )
                            pointers.aux_page_counts = torch.minimum(
                                pointers.aux_page_counts,
                                a_cap.to(pointers.aux_page_counts.dtype),
                            )
                        async_load_tensors = pointers
                        new_async_task = DeferredAsyncLoad(
                            kv=kv,
                            ctx=ctx,
                            worker_view=worker_view,
                            new_load_global=list(new_load_global),
                            mode="dual",
                            payload=pointers,
                            timing=timing,
                            register_async_load=register_async_load,
                            upgrade_async_load=upgrade_async_load,
                        )
                    else:
                        if getattr(gpu_manager, "kv_ownership", None) is not None:
                            # The sequence-id load copies a LEADING host run;
                            # a context-parallel rank needs its owned pages.
                            # Only the dual path implements that filter.
                            raise RuntimeError(
                                "context-parallel host KV restore is "
                                "implemented only for the dual (DSA) KV "
                                "coordinator"
                            )
                        sequence_tensor = torch.tensor(new_load_global, dtype=torch.int64, device="cpu")
                        skip_offsets = None
                        if hasattr(gpu_manager, "get_load_skip_leading_pages"):
                            candidate_skips = gpu_manager.get_load_skip_leading_pages(
                                new_load_global
                            )
                            if any(int(v) > 0 for v in candidate_skips.tolist()):
                                skip_offsets = candidate_skips
                        if hasattr(worker_view, "async_load_layer_paged_kv_to_device_flat"):
                            (
                                active_page_counts,
                                total_pages_per_seq,
                                k_ptrs,
                                v_ptrs,
                            ) = gpu_manager.get_flat_2d_page_pointers_for_sequences(
                                new_load_global,
                                skip_leading_pages=skip_offsets,
                            )
                            if copy_counts is not None:
                                cap = (
                                    torch.clamp(copy_counts - skip_offsets.to(copy_counts.dtype), min=0)
                                    if skip_offsets is not None
                                    else copy_counts
                                )
                                active_page_counts = torch.minimum(
                                    active_page_counts,
                                    cap.to(active_page_counts.dtype),
                                )
                            async_load_tensors = {
                                'k_ptrs': k_ptrs, 'v_ptrs': v_ptrs,
                                'sequence_tensor': sequence_tensor,
                                'active_page_counts': active_page_counts,
                                'total_pages_per_seq': total_pages_per_seq,
                                'host_page_offsets': skip_offsets,
                            }
                            new_async_task = DeferredAsyncLoad(
                                kv=kv,
                                ctx=ctx,
                                worker_view=worker_view,
                                new_load_global=list(new_load_global),
                                mode="single_flat",
                                payload=async_load_tensors,
                                timing=timing,
                                register_async_load=register_async_load,
                            )
                        else:
                            if skip_offsets is not None:
                                raise RuntimeError(
                                    "skipping already-resident shared prefix pages "
                                    "during async H2D load requires flat 2D load support"
                                )
                            k_ptrs, v_ptrs = (
                                gpu_manager.get_padded_3d_page_pointers_for_sequences(
                                    new_load_global
                                )
                            )
                            active_page_counts = (
                                copy_counts if copy_counts is not None
                                else gpu_manager.export_sequence_page_counts(
                                    new_load_global
                                )
                            )
                            async_load_tensors = {
                                'k_ptrs': k_ptrs, 'v_ptrs': v_ptrs,
                                'sequence_tensor': sequence_tensor,
                                'active_page_counts': active_page_counts,
                            }
                            new_async_task = DeferredAsyncLoad(
                                kv=kv,
                                ctx=ctx,
                                worker_view=worker_view,
                                new_load_global=list(new_load_global),
                                mode="single_3d",
                                payload=async_load_tensors,
                                timing=timing,
                                register_async_load=register_async_load,
                            )

        timing.num_loaded = len(new_load_uuids)

        return (
            decode_uuids, batch, new_async_task, new_load_uuids,
            new_load_local, new_load_global, False, async_load_tensors,
        )


def page_boundary_fast(
    ctx,
    decode_uuids,
    batch,
    gpu_manager,
    pending_async_load_task,
    pending_load_uuids,
    pending_load_local_indices,
    pending_load_global_ids,
    *,
    timing,
    dispatch_page_boundary: Callable,
    kv_engine: KVPageBoundaryProtocol | None = None,
    kv_capacity_engine: KVPageBoundaryProtocol | None = None,
    decode_state=None,
    kv_state=None,
    async_dma=None,
    rank_sync=None,
    phase_runtime=None,
    boundary_planner=None,
    boundary_executor=None,
    completion: Optional[CompletionIO] = None,
    is_sequence_completed: Optional[Callable] = None,
    query_book=None,
    phase_state=None,
    attn_wrapper=None,
    enable_decode_preemption: bool = False,
    host_kv_watermark: int = 0,
    require_decode_tokens_read=None,
    wait_pending_kv_append_tasks=None,
    finalize_async_load_minimal=None,
    rebuild_page_table_for_batch=None,
    plan_boundary=None,
    apply_boundary_decisions=None,
    sync_decode_moe_rank_counts=None,
    advance_boundary_count=None,
    check_host_kv_watermark_trigger=None,
    deadline_check=None, shutdown_probe=None,
):
    """Dispatch a boundary using direct single-writer state owners."""
    from batchgen.worker.deferred_readback import DeferredTokenReadbackError

    kv = kv_engine if kv_engine is not None else kv_capacity_engine
    if kv is None:
        raise ValueError("page_boundary_fast requires kv_engine or kv_capacity_engine")

    if require_decode_tokens_read is None:
        def require_decode_tokens_read(where: str) -> None:
            if decode_state is not None and decode_state.decode_tokens_unread:
                raise DeferredTokenReadbackError(
                    f"Rank {ctx.facts.rank}: {where} needs this rank's host "
                    "tokens, but the last decode step's sampled-token readback "
                    "is still pending; drain it before calling here"
                )

    if wait_pending_kv_append_tasks is None:
        def wait_pending_kv_append_tasks(**kwargs):
            return kv._wait_pending_kv_append_tasks(
                ctx, async_dma=async_dma, **kwargs
            )

    if finalize_async_load_minimal is None:
        def finalize_async_load_minimal(
            task, p_uuids, p_local, p_global, cur_uuids, cur_batch, gpu_mgr
        ):
            return kv._finalize_async_load_minimal(
                ctx,
                task,
                p_uuids,
                p_local,
                p_global,
                cur_uuids,
                cur_batch,
                gpu_mgr,
                query_book,
                on_async_load_complete=async_dma.clear_async_load_tensors,
            )

    if rebuild_page_table_for_batch is None:
        def rebuild_page_table_for_batch(cur_batch, gpu_mgr):
            return kv.rebuild_page_table_for_batch(
                cur_batch,
                gpu_mgr,
                rank=ctx.facts.rank,
                global_batch=ctx.sched.pool,
                phase_state=phase_state,
                attn_wrapper=attn_wrapper,
                seq_table=ctx.sched.seq_table,
            )

    if plan_boundary is None:
        planner = boundary_planner
        if planner is None:
            from batchgen.worker.admission.boundary_planner import (
                BoundaryPlanner,
            )
            planner = BoundaryPlanner()

        def plan_boundary(cur_uuids, gpu_mgr, cur_timing, t0, **wait_hooks):
            return planner.plan(
                ctx,
                is_sequence_completed,
                int(getattr(phase_runtime, "decode_padding_bsz", 0) or 0),
                cur_uuids,
                gpu_mgr,
                cur_timing,
                t0,
                kv_engine=kv,
                phase_runtime=phase_runtime,
                kv_state=kv_state, **wait_hooks,
            )

    if apply_boundary_decisions is None:
        executor = boundary_executor if boundary_executor is not None else BoundaryExecutor()

        def apply_boundary_decisions(
            decisions,
            cur_uuids,
            cur_batch,
            gpu_mgr,
            worker_view,
            global_seq_state,
            chunk_size,
            cur_timing,
            boundary_start,
            t0, **wait_hooks,
        ):
            async_dma.require_no_pending_async_load()
            *outcome, _ = executor.apply(
                ctx,
                completion,
                decisions,
                cur_uuids,
                cur_batch,
                gpu_mgr,
                worker_view,
                global_seq_state,
                chunk_size,
                cur_timing,
                boundary_start,
                t0,
                async_dma=async_dma, lifecycle_observer=ctx.lifecycle_observer,
                kv_engine=kv, **wait_hooks,
            )
            return tuple(outcome)

    if sync_decode_moe_rank_counts is None:
        def sync_decode_moe_rank_counts(cur_batch, *, reason: str, **wait_hooks):
            return rank_sync.sync_decode_moe_rank_counts(
                ctx, cur_batch, reason=reason, decode_state=decode_state, **wait_hooks
            )

    if advance_boundary_count is None:
        def advance_boundary_count() -> int:
            return decode_state.advance_boundary_count()

    if check_host_kv_watermark_trigger is None:
        def check_host_kv_watermark_trigger() -> bool:
            return kv._check_host_kv_watermark_trigger(
                rank=ctx.facts.rank,
                local_rank=ctx.facts.local_rank,
                world_size=ctx.facts.world_size,
                enable_decode_preemption=enable_decode_preemption,
                enable_host_kv_eviction=ctx.facts.enable_host_kv_eviction,
                host_kv_watermark=host_kv_watermark,
                pool=ctx.sched.pool, device=ctx.facts.device, deadline_check=deadline_check, shutdown_probe=shutdown_probe,
                _get_host_kv_utilization=lambda: kv._get_host_kv_utilization(ctx),
                _credit_reclaimable_prefix_pages=lambda stats: kv._credit_reclaimable_prefix_pages(ctx, stats),
            )

    kwargs = {}
    if deadline_check is not None:
        kwargs["deadline_check"] = deadline_check
    if shutdown_probe is not None:
        kwargs["shutdown_probe"] = shutdown_probe
    outcome = dispatch_page_boundary(
        decode_uuids=decode_uuids,
        batch=batch,
        gpu_manager=gpu_manager,
        pending_async_load_task=pending_async_load_task,
        pending_load_uuids=pending_load_uuids,
        pending_load_local_indices=pending_load_local_indices,
        pending_load_global_ids=pending_load_global_ids,
        rank=ctx.facts.rank,
        world_size=ctx.facts.world_size,
        torch_device=ctx.facts.device,
        core_engine=ctx.core_engine,
        global_batch=ctx.sched.pool,
        local_to_uuid_map=ctx.sched.seq_table.local_to_uuid,
        cb_debug=BATCHGEN_CB_DEBUG,
        require_decode_tokens_read=require_decode_tokens_read,
        wait_pending_kv_append_tasks=wait_pending_kv_append_tasks,
        finalize_async_load_minimal=finalize_async_load_minimal,
        rebuild_page_table_for_batch=rebuild_page_table_for_batch,
        indices=_index_request(ctx),
        plan_boundary=plan_boundary,
        apply_boundary_decisions=apply_boundary_decisions,
        sync_decode_moe_rank_counts=sync_decode_moe_rank_counts,
        advance_boundary_count=advance_boundary_count,
        kv_engine=kv,
        ctx=ctx,
        check_host_kv_watermark_trigger=check_host_kv_watermark_trigger,
        timing=timing,
        **kwargs,
    )
    return (
        outcome.decode_uuids,
        outcome.batch,
        outcome.new_async_task,
        outcome.new_load_uuids,
        outcome.new_load_local,
        outcome.new_load_global,
        outcome.timing,
        outcome.watermark_triggered,
    )
