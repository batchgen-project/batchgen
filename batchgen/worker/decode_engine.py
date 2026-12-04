"""Decoupled GPU decode loop behind a model-state binder."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Protocol

import torch
import torch.distributed as dist

from batchgen import lifespan
from batchgen.eventlog.counters import STEP_COUNTERS_INTERVAL_S, StepCounters
from batchgen.lifespan import SeqEvent
from batchgen.prefill.batch_order import local_indices_to_uuid_order
from batchgen.sampling import greedy_decode
from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker.decode_profile import DecodeProfileCapture
from batchgen.worker.deferred_readback import (
    DeferredTokenReadbackError,
    PendingDecodeStep,
    TokenReadbackRing,
    deferred_decode_step_marks,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.sampling_residency import DecodeSamplingResidency
from batchgen.worker.step_timing import (
    FORWARD_EVENT_RING_SLOTS,
    ForwardEventRing,
    accumulate_decode_step_split,
    format_decode_step_split,
    new_decode_step_split,
)

# ``_wait_decode_tokens``' two outcomes (single owner; the worker imports
# them).  COMPLETED is exactly what ``synchronize()`` guarantees: the step's
# device work is done and its readback buffers hold this step's tokens.
# ABANDONED means the cohort is being torn down and the event may never fire,
# so none of the step's outputs may be read.
_DECODE_WAIT_COMPLETED = "completed"
_DECODE_WAIT_ABANDONED = "abandoned"
DECODE_DEFERRED_TOKEN_READBACK = True
# Env-evaluated debug flags, evaluated once here (single owner; the worker
# imports them).
# Debug logging level for continuous batching page boundary.
BATCHGEN_CB_DEBUG = os.environ.get("BATCHGEN_CB_LOG", "").upper() == "DEBUG"
# Optional decode-time invariant check: assert cache_seqlens <= gpu_pages_allocated * PAGE_SIZE.
BATCHGEN_DECODE_ASSERT = os.environ.get("BATCHGEN_DECODE_ASSERT", "0") == "1"
# Multi-batch diagnostic logging for investigating metadata corruption.
BATCHGEN_MULTI_BATCH_DIAG = os.environ.get("BATCHGEN_MULTI_BATCH_DIAG", "0") == "1"


def format_device_memory_fields(mem_get_info) -> str:
    """`` dev_mem_used_gib=U dev_mem_total_gib=T`` for the rank-0 heartbeat.

    ``mem_get_info`` is ``torch.cuda.mem_get_info`` bound to this rank's
    device — one driver query per throttled heartbeat, no synchronization —
    or None when no device is present, which the fields then say explicitly
    instead of being dropped. Appended after the heartbeat's existing
    optional fields, so every earlier byte of the line is unchanged.
    """
    if mem_get_info is None:
        return " dev_mem_used_gib=nodevice dev_mem_total_gib=nodevice"
    free_bytes, total_bytes = mem_get_info()
    gib = 1024 ** 3
    return (
        f" dev_mem_used_gib={(total_bytes - free_bytes) / gib:.2f}"
        f" dev_mem_total_gib={total_bytes / gib:.2f}"
    )


@dataclass(frozen=True)
class DecodeStepHeartbeatOutcome:
    heartbeat_last_time: float
    heartbeat_tokens: int
    step_split: List[float]
    bad_rows_drain_due: bool


def record_decode_step_heartbeat(
    *,
    rank,
    cumulative_decode_iterations,
    decode_uuids,
    global_batch,
    step_counters,
    heartbeat_last_time,
    heartbeat_tokens,
    step_split,
    forward_event_ring,
    pending_step,
    bad_rows_drain_due,
    sampling_residency,
    profile_log_suffix,
    device_memory_query,
    warn_sampling_bad_rows,
) -> DecodeStepHeartbeatOutcome:
    _step_now_s = time.perf_counter()
    _step_rows = len(decode_uuids)
    step_counters.add_step(_step_now_s, _step_rows)
    step_counters.maybe_emit(_step_now_s, STEP_COUNTERS_INTERVAL_S)

    # Rate-limited decode heartbeat (rank 0, ~every 30 s) so the log
    # monitor sees liveness during long decode phases
    heartbeat_tokens += _step_rows
    if rank == 0 and _step_now_s - heartbeat_last_time >= 30.0:
        _hb_elapsed = time.perf_counter() - heartbeat_last_time
        _hb_finished = len(global_batch.get_sequences_by_status(SequenceStatus.COMPLETED))
        _split_txt = ""
        if step_split[0] > 0:
            _split_txt = " " + format_decode_step_split(step_split)
            step_split = new_decode_step_split()
        _split_txt += forward_event_ring.take_summary()
        logging.info(
            f"[DECODE] step={cumulative_decode_iterations} "
            f"active={len(decode_uuids)} finished={_hb_finished} "
            f"tok/s={heartbeat_tokens / _hb_elapsed:.2f}{_split_txt}"
            f"{profile_log_suffix()}"
            f"{format_device_memory_fields(device_memory_query)}"
        )
        # The sampling fallback count is now accumulated on device so
        # the step path never reads it back. Drain it here, where the
        # sampled-token readback has already caught the device up, so an
        # invalid-probability row still surfaces instead of going silent.
        # With a deferred step in flight the device has NOT caught up
        # (that read would stall a whole forward), so the drain moves to
        # the next pipeline drain at the page boundary.
        if pending_step is not None:
            bad_rows_drain_due = True
        else:
            warn_sampling_bad_rows(sampling_residency)
        heartbeat_last_time = time.perf_counter()
        heartbeat_tokens = 0

    return DecodeStepHeartbeatOutcome(
        heartbeat_last_time=heartbeat_last_time,
        heartbeat_tokens=heartbeat_tokens,
        step_split=step_split,
        bad_rows_drain_due=bad_rows_drain_due,
    )


@dataclass(frozen=True)
class HostKVHealthLogOutcome:
    hkv_last_time: float


def record_host_kv_health(
    *,
    local_rank,
    hkv_last_time,
    log_host_kv_health,
) -> HostKVHealthLogOutcome:
    # Host KV is shared per node, so local rank 0 of every node reports
    # its own regions; the audit walks the region under its locks, which
    # is why it rides this ~30 s cadence and never runs per step.
    if local_rank == 0 and time.perf_counter() - hkv_last_time >= 30.0:
        log_host_kv_health()
        hkv_last_time = time.perf_counter()

    return HostKVHealthLogOutcome(hkv_last_time=hkv_last_time)


def finish_decode_round(
    *,
    rank,
    pending_step,
    wait_pending_kv_append_tasks,
    pending_async_task,
    torch_device,
    step_counters,
    step_counters_interval_s,
    step_split,
    fwd_ring,
    profile_capture,
    probe,
    teardown_decode_model_state,
    cumulative_decode_boundaries,
    cumulative_decode_iterations,
    cumulative_forward_ms,
    cumulative_boundary_ms,
    cb_debug,
    decision_interval,
    disable_decode_watchdog,
) -> None:
    # Cleanup
    if pending_step is not None:
        # Every loop exit leaves through the page boundary, which drains
        # the deferred step; a step still pending here means an exit path
        # skipped that drain and its tokens would be lost.
        raise DeferredTokenReadbackError(
            f"Rank {rank}: decode loop exited with the sampled tokens of "
            f"local step {pending_step.local_iteration} still unread"
        )
    wait_pending_kv_append_tasks(sync_distributed_errors=True)
    if pending_async_task is not None:
        pending_async_task.wait()
        torch.cuda.synchronize(torch_device)
    _step_now_s = time.perf_counter()
    step_counters.end_round(_step_now_s)
    step_counters.maybe_emit(_step_now_s, step_counters_interval_s)
    # Decode intervals shorter than the 30 s heartbeat (128-token probes,
    # small admission waves) would otherwise never report their step split.
    if rank == 0 and step_split[0] > 0:
        logging.info(
            f"[DECODE] interval end: steps={int(step_split[0])} "
            f"{format_decode_step_split(step_split)}{fwd_ring.take_summary()}"
            f"{profile_capture.log_suffix()}"
        )
    if probe is not None:
        # The loop exits after the last step's readback, so its pair has
        # completed; this harvest still never waits.
        for _tag, _elapsed_ms in fwd_ring.harvest():
            probe.record(_tag, _elapsed_ms)
        if rank == 0:
            logging.info(probe.report())

    teardown_decode_model_state()
    # Summary (uses cumulative counters for accurate cross-round totals)
    # Only show when BATCHGEN_CB_LOG=DEBUG
    if rank == 0 and cumulative_decode_boundaries > 0 and cb_debug:
        avg_forward = cumulative_forward_ms / cumulative_decode_iterations if cumulative_decode_iterations > 0 else 0
        avg_round = cumulative_boundary_ms / cumulative_decode_boundaries
        logging.debug(
            f"\n{'='*50}\n"
            f"DECODE SUMMARY (Rank 0)\n"
            f"{'='*50}\n"
            f"Total Iterations: {cumulative_decode_iterations}, Total Rounds: {cumulative_decode_boundaries}\n"
            f"Avg forward: {avg_forward:.2f}ms\n"
            f"Avg round overhead: {avg_round:.2f}ms\n"
            f"Round overhead/token: {avg_round / decision_interval:.3f}ms\n"
            f"{'='*50}"
        )

    disable_decode_watchdog()


@dataclass(frozen=True)
class DecodeStepCountOutcome:
    local_iteration: int
    cumulative_decode_iterations: int


def advance_decode_step_counts(
    *,
    local_iteration,
    cumulative_decode_iterations,
) -> DecodeStepCountOutcome:
    local_iteration += 1
    cumulative_decode_iterations += 1

    return DecodeStepCountOutcome(
        local_iteration=local_iteration,
        cumulative_decode_iterations=cumulative_decode_iterations,
    )


@dataclass(frozen=True)
class DecodeRoundPrepOutcome:
    pending_async_task: object | None
    pending_load_uuids: list[str]
    pending_load_local: list[int]
    pending_load_global: list[int]


def prepare_decode_round(
    *,
    batch: list[int],
    local_to_uuid_map: Mapping[int, str],
    sequences_with_gpu_kv: GpuResidencySet,
) -> DecodeRoundPrepOutcome:
    pending_async_task = None
    pending_load_uuids = []
    pending_load_local = []
    pending_load_global = []

    # Validation
    for local_idx in batch:
        uuid = local_to_uuid_map.get(local_idx)
        if uuid and uuid not in sequences_with_gpu_kv:
            sequences_with_gpu_kv.mark_resident(uuid)

    return DecodeRoundPrepOutcome(
        pending_async_task=pending_async_task,
        pending_load_uuids=pending_load_uuids,
        pending_load_local=pending_load_local,
        pending_load_global=pending_load_global,
    )


@dataclass(frozen=True)
class DecodeRoundObservabilityOutcome:
    local_iteration: int
    last_boundary: int
    global_batch_size: int
    force_host_boundary: bool
    max_batch_size: int
    cumulative_decode_iterations: int
    cumulative_decode_boundaries: int
    cumulative_boundary_ms: float
    cumulative_forward_ms: float
    page_table_verified_this_batch: bool
    new_tokens_pinned: torch.Tensor
    new_tokens_ready: torch.cuda.Event
    deferred_readback: bool
    readback_ring: TokenReadbackRing | None
    pending_step: PendingDecodeStep | None
    bad_rows_drain_due: bool
    sampling_residency: DecodeSamplingResidency
    heartbeat_last_time: float
    heartbeat_tokens: int
    device_memory_query: Callable[[], tuple[int, int]] | None
    step_counters: StepCounters
    hkv_last_time: float
    step_split: List[float]
    forward_event_ring: ForwardEventRing
    probe: Any
    probe_adapter: Any
    probe_round_request: Any
    probe_mismatch_logged: bool
    decode_step_graph: Any


def initialize_decode_round_observability(
    *,
    rank,
    batch,
    global_batch,
    cumulative_decode_iterations,
    cumulative_decode_boundaries,
    cumulative_boundary_ms,
    cumulative_forward_ms,
    host_capacity_due_all_ranks,
    sync_decode_moe_rank_counts,
    model_parameters,
    torch_device,
    device_memory_query,
    step_counters,
    probe,
    probe_adapter,
    probe_round_request,
    read_decode_step_graph,
) -> DecodeRoundObservabilityOutcome:
    # Local iteration counter (for boundary interval tracking within this decode round)
    local_iteration = 0
    last_boundary = 0
    global_batch_size = len(global_batch)
    # Re-entry can be admitted with exactly enough host capacity for the
    # current context.  Force one planner pass before the first forward so
    # the next token never relies on an emergency append allocation.
    force_host_boundary = host_capacity_due_all_ranks(batch)

    # ========== INITIAL MOE BUFFER SYNC ==========
    # Sync buffer size BEFORE first forward pass to prevent overflow.
    # The boundary sync (in _page_boundary_fast) only happens after DECISION_INTERVAL
    # iterations, but the first forward pass runs immediately. Without this sync,
    # if one rank has more tokens than the initial estimate (ceil(total/world_size)),
    # we get buffer overflow.
    max_batch_size = sync_decode_moe_rank_counts(batch, reason="decode_entry")

    # OPTIMIZATION: Track if page table was verified since last batch change
    # Avoids redundant page table checks between boundaries
    _page_table_verified_this_batch = True  # Start True after entry check

    # P0: Pre-allocate pinned memory and one reusable completion event for the
    # only mandatory steady-state GPU→CPU dependency: the sampled token IDs.
    _new_tokens_pinned = torch.empty(max(max_batch_size, 1), 1, dtype=torch.long, pin_memory=True)
    _new_tokens_ready = torch.cuda.Event()
    # Deferred readback (DECODE_DEFERRED_TOKEN_READBACK): two alternating
    # pinned slots so the in-flight step's copy never targets the buffer
    # the host is about to read, plus the one launched-but-unread step.
    # Read once per round so the loop never mixes the two step shapes.
    _deferred_readback = DECODE_DEFERRED_TOKEN_READBACK
    _readback_ring = None
    if _deferred_readback:
        _readback_ring = TokenReadbackRing(
            max(max_batch_size, 1),
            lambda n: torch.empty(n, 1, dtype=torch.long, pin_memory=True),
            torch.cuda.Event,
        )
    _pending_step = None
    _bad_rows_drain_due = False

    # Device-resident per-request sampling parameters. Rebuilding them each
    # step meant three `torch.tensor(..., device=cuda)` calls, i.e. three
    # pageable-source H2D copies that block the host until the whole-model
    # graph replay already queued on this stream retires. Resident, the step
    # path does one integer compare and three slices instead.
    #
    # Local to this decode round for the same reason as the accumulators
    # above: a hot reload rebinds methods on the live worker, so a device
    # buffer kept on `worker` could outlive a slot-layout change. A new round
    # starts a new residency.
    _model_device = next(model_parameters()).device
    if _model_device != torch_device:
        raise RuntimeError(
            f"Rank {rank}: decode device mismatch — model parameters are "
            f"on {_model_device} but worker torch_device is {torch_device}; "
            "the resident sampling tensors would be allocated on the wrong device"
        )
    _sampling_residency = DecodeSamplingResidency(
        max(max_batch_size, 1), torch_device
    )

    # Heartbeat state for the rate-limited [DECODE] progress line below
    _hb_last_time = time.perf_counter()
    _hb_tokens = 0
    # Per-worker step counters behind the rate-limited ``step.counters``
    # event. Plain ints/floats that persist across decode rounds, so a
    # window spanning several short rounds still reports.
    _step_counters = step_counters
    if _step_counters is None:
        _step_counters = StepCounters(logging.getLogger(__name__), _hb_last_time)
    _step_counters.begin_round(_hb_last_time)
    # Host-KV health line: same cadence, one per node (see _log_host_kv_health)
    _hkv_last_time = time.perf_counter()

    # Per-step CPU wall split, averaged into the rank-0 heartbeat. Local to
    # this decode round: a hot reload rebinds methods on the live worker,
    # so an accumulator kept on ``worker`` could outlive a slot-layout change.
    _step_split = new_decode_step_split()
    # Device-side time of the forward+sample segment from reusable timing
    # events, so the heartbeat reports real GPU forward time next to the
    # CPU split. The ring never makes the host wait (see
    # batchgen.worker.step_timing). Its record points sit in this loop
    # body, outside any graph capture: every capture site is a scoped
    # ``torch.cuda.graph`` context that ends before its callee returns
    # here, and this loop only replays graphs (a missing whole-model
    # bucket falls back to eager below instead of capturing).
    _fwd_ring = ForwardEventRing(
        FORWARD_EVENT_RING_SLOTS,
        lambda: torch.cuda.Event(enable_timing=True),
    )
    # Criticality probe of the resident graph, if this round's configure
    # installed one. Each replayed step's ring pair is tagged with the
    # probe's level, so the harvested device times feed it with no wait of
    # their own. A job admitted mid-round with a different request is
    # reported once and ignored: the graph is fixed until the next
    # configure.
    _probe = probe
    _probe_adapter = probe_adapter
    _probe_round_request = probe_round_request
    _probe_mismatch_logged = False
    if _probe is not None:
        _probe.begin_round()

    # Model-owned decode-graph step policy (None for a model without
    # one). The strategy manager rebuilds it only at a decode configure,
    # never mid-round, so one read per round is the live handle. The
    # driver owns the per-step dispatch below: arm the step, replay the
    # whole-model graph when the policy says so, otherwise run the same
    # eager forward (the policy's per-layer hooks may then replay layer
    # spans while the step stays armed).
    _decode_step_graph = read_decode_step_graph()

    return DecodeRoundObservabilityOutcome(
        local_iteration=local_iteration,
        last_boundary=last_boundary,
        global_batch_size=global_batch_size,
        force_host_boundary=force_host_boundary,
        max_batch_size=max_batch_size,
        cumulative_decode_iterations=cumulative_decode_iterations,
        cumulative_decode_boundaries=cumulative_decode_boundaries,
        cumulative_boundary_ms=cumulative_boundary_ms,
        cumulative_forward_ms=cumulative_forward_ms,
        page_table_verified_this_batch=_page_table_verified_this_batch,
        new_tokens_pinned=_new_tokens_pinned,
        new_tokens_ready=_new_tokens_ready,
        deferred_readback=_deferred_readback,
        readback_ring=_readback_ring,
        pending_step=_pending_step,
        bad_rows_drain_due=_bad_rows_drain_due,
        sampling_residency=_sampling_residency,
        heartbeat_last_time=_hb_last_time,
        heartbeat_tokens=_hb_tokens,
        device_memory_query=device_memory_query,
        step_counters=_step_counters,
        hkv_last_time=_hkv_last_time,
        step_split=_step_split,
        forward_event_ring=_fwd_ring,
        probe=_probe,
        probe_adapter=_probe_adapter,
        probe_round_request=_probe_round_request,
        probe_mismatch_logged=_probe_mismatch_logged,
        decode_step_graph=_decode_step_graph,
    )


@dataclass(frozen=True)
class PageBoundaryOutcome:
    decode_uuids: list[str]
    batch: list[int]
    new_async_task: object | None
    new_load_uuids: list[str]
    new_load_local: list[int]
    new_load_global: list[int]
    # The caller constructs the timing-stats object (its class lives above
    # this layer); the dispatch only fills and returns it.
    timing: Any
    watermark_triggered: bool


def dispatch_page_boundary(
    *,
    decode_uuids,
    batch,
    gpu_manager,
    pending_async_load_task,
    pending_load_uuids,
    pending_load_local_indices,
    pending_load_global_ids,
    rank,
    world_size,
    torch_device,
    core_engine,
    global_batch,
    local_to_uuid_map,
    cb_debug,
    require_decode_tokens_read,
    wait_pending_kv_append_tasks,
    finalize_async_load_minimal,
    rebuild_page_table_for_batch,
    local_indices_to_global_seq_ids,
    plan_boundary,
    apply_boundary_decisions,
    sync_decode_moe_rank_counts,
    get_local_indices_for_uuids,
    advance_boundary_count,
    get_effective_chunk_size,
    check_host_kv_watermark_trigger,
    timing,
) -> PageBoundaryOutcome:
    # Completion, eviction and load decisions read every row's stop state;
    # a deferred step's tokens must already be consumed on this rank.
    require_decode_tokens_read("_page_boundary_fast")
    boundary_start = time.perf_counter()

    # ========== PHASE 0: Wait for pending async operations ==========
    t0 = time.perf_counter()
    timing.num_kv_append_tasks = wait_pending_kv_append_tasks(sync_distributed_errors=True)
    timing.wait_kv_append_ms = (time.perf_counter() - t0) * 1000

    # Validate the entry UUID set before any conditional pending-load/empty
    # return.  Otherwise one rank can return while another enters the Phase 1
    # all-gather, deadlocking the process group.  This is deliberately a
    # cheap object gather at the boundary; the normal non-empty path performs
    # the full payload gather below as its next collective.
    t_sync = time.perf_counter()
    if world_size > 1:
        local_decode_set = tuple(sorted(set(decode_uuids)))
        all_decode_sets = [None] * world_size
        dist.all_gather_object(all_decode_sets, local_decode_set)
        all_sets_equal = all(s == local_decode_set for s in all_decode_sets if s is not None)
        if not all_sets_equal:
            logging.error(
                f"Rank {rank}: decode_uuids DESYNC detected at boundary start: "
                f"rank_sets={all_decode_sets}"
            )
            raise RuntimeError(
                "[SCHED_INVARIANT] decode UUID set diverged before boundary "
                "pending-load/empty handling"
            )
    timing.sync_decode_uuids_ms = (time.perf_counter() - t_sync) * 1000

    # Integrate previous async load if any
    if pending_load_uuids:  # ALL ranks have identical pending_load_uuids
        t0 = time.perf_counter()

        if cb_debug:
            logging.debug(
                f"Rank {rank}: Integrating {len(pending_load_uuids)} async-loaded sequences"
            )

        if pending_async_load_task is not None:
            pending_async_load_task.wait()
            torch.cuda.synchronize(torch_device)

        timing.wait_async_load_ms = (time.perf_counter() - t0) * 1000

        # barrier ensures all ranks finish async load before continuing
        dist.barrier()

        t0 = time.perf_counter()
        decode_uuids, batch = finalize_async_load_minimal(
            pending_async_load_task,
            pending_load_uuids,
            pending_load_local_indices,
            pending_load_global_ids,
            decode_uuids,
            batch,
            gpu_manager
        )
        timing.finalize_load_ms = (time.perf_counter() - t0) * 1000

        # Rebuild page table to include newly loaded sequences
        if batch and gpu_manager is not None and gpu_manager.is_initialized:
            rebuild_page_table_for_batch(batch, gpu_manager)
            # Verify page table matches batch, fix if needed
            if gpu_manager._gpu_page_table_manager:
                post_finalize_slot_order = list(gpu_manager._gpu_page_table_manager.slot_to_seq_id) if gpu_manager._gpu_page_table_manager.slot_to_seq_id else []
                post_finalize_batch_global_ids = local_indices_to_global_seq_ids(batch)
                if post_finalize_slot_order != post_finalize_batch_global_ids:
                    gpu_manager.rebuild_page_table(post_finalize_batch_global_ids)

    if not decode_uuids:
        timing.total_ms = (time.perf_counter() - boundary_start) * 1000
        return PageBoundaryOutcome(decode_uuids, batch, None, [], [], [], timing, False)

    decisions, global_seq_state, worker_view, chunk_size, t0 = plan_boundary(
        decode_uuids, gpu_manager, timing, t0,
    )

    (
        decode_uuids, batch, new_async_task, new_load_uuids,
        new_load_local, new_load_global, no_decode_rows_left,
    ) = apply_boundary_decisions(
        decisions, decode_uuids, batch, gpu_manager, worker_view,
        global_seq_state, chunk_size, timing, boundary_start, t0,
    )
    if no_decode_rows_left:
        return PageBoundaryOutcome(decode_uuids, batch, None, [], [], [], timing, False)

    # ========== FINAL PAGE TABLE REBUILD ==========
    t0 = time.perf_counter()
    if cb_debug:
        global_ids_for_rebuild = local_indices_to_global_seq_ids(batch) if batch else []
        logging.debug(
            f"Rank {rank}: FINAL REBUILD: batch_size={len(batch)}, "
            f"global_ids_count={len(global_ids_for_rebuild)}"
        )
    rebuild_page_table_for_batch(batch, gpu_manager)
    if cb_debug and gpu_manager and gpu_manager.is_initialized:
        mgr = gpu_manager._gpu_page_table_manager
        if mgr and mgr.gpu_table is not None:
            logging.debug(
                f"Rank {rank}: After rebuild: gpu_table.shape={mgr.gpu_table.shape}, "
                f"slot_to_seq_id_len={len(mgr.slot_to_seq_id)}"
            )
    timing.rebuild_ms = (time.perf_counter() - t0) * 1000

    # ========== UPDATE MOE BUFFER SIZE ==========
    # Find max batch size across all ranks to minimize all-gather/all-reduce communication
    t0 = time.perf_counter()
    sync_decode_moe_rank_counts(batch, reason="page_boundary")
    timing.moe_buffer_update_ms = (time.perf_counter() - t0) * 1000

    # ========== SINGLE FINAL BARRIER ==========
    t0 = time.perf_counter()
    dist.barrier()
    timing.barrier_ms = (time.perf_counter() - t0) * 1000

    # ========== COLLECT STATUS COUNTS ==========
    timing.total_active = len(decode_uuids)
    timing.total_prefilled = len(global_batch.get_sequences_by_status(SequenceStatus.PREFILLED))
    timing.total_completed_cumulative = len(global_batch.get_sequences_by_status(SequenceStatus.COMPLETED))

    # ========== VERIFY BATCH CONSISTENCY ==========
    # Compare the LOCAL batch against the LOCAL subset of decode_uuids.
    # (Earlier versions passed the full cross-rank decode_uuids to
    # batch_matches_expected_uuid_order, which returns False whenever
    # len(batch) != len(decode_uuids) — i.e., always on world_size > 1.
    # The self-assignment `batch = expected_local` that followed was a
    # no-op; the error line was spurious noise.)
    expected_local = get_local_indices_for_uuids(decode_uuids)
    if list(batch) != expected_local:
        actual_uuids = local_indices_to_uuid_order(batch, local_to_uuid_map)
        expected_uuids_local = [
            local_to_uuid_map.get(idx) for idx in expected_local
        ]
        logging.error(
            f"Rank {rank}: BATCH MISMATCH after boundary! "
            f"batch={batch} expected_local={expected_local} "
            f"actual_uuids={actual_uuids} expected_uuids={expected_uuids_local}"
        )
        batch = expected_local
        rebuild_page_table_for_batch(batch, gpu_manager)
        logging.info(f"Rank {rank}: Page table rebuilt after batch correction")

    # FINAL VERIFICATION: Ensure page table matches batch before returning
    if batch and gpu_manager and gpu_manager.is_initialized:
        mgr = gpu_manager._gpu_page_table_manager
        if mgr and mgr.gpu_table is not None:
            if len(mgr.slot_to_seq_id) != len(batch):
                logging.error(
                    f"Rank {rank}: CRITICAL - Page table STILL mismatched at function return! "
                    f"active_slots={len(mgr.slot_to_seq_id)}, batch_size={len(batch)}, "
                    f"gpu_table.shape={tuple(mgr.gpu_table.shape)}"
                )

    timing.total_ms = (time.perf_counter() - boundary_start) * 1000

    # Periodic host KV diagnostic summary
    boundary_count = advance_boundary_count()
    if rank == 0 and cb_debug and boundary_count % 10 == 0:
        worker_view = getattr(core_engine, "host_paged_kv_worker_view", None)
        if worker_view is not None:
            hs = worker_view.get_stats()
            used = hs.num_total_pages - hs.num_free_pages
            pct = (used / hs.num_total_pages * 100) if hs.num_total_pages > 0 else 0
            # Gather status counts
            status_counts = {}
            for s in SequenceStatus:
                cnt = len(global_batch.get_sequences_by_status(s))
                if cnt > 0:
                    status_counts[s.name] = cnt
            # Per-sequence host page stats
            host_pages_list = []
            for uuid in decode_uuids:
                seq = global_batch.get_sequence(uuid)
                if seq is not None:
                    host_pages_list.append(seq.host_pages_allocated)
            chunk_val = get_effective_chunk_size()
            hp_min = min(host_pages_list) if host_pages_list else 0
            hp_max = max(host_pages_list) if host_pages_list else 0
            hp_avg = sum(host_pages_list) / len(host_pages_list) if host_pages_list else 0
            logging.info(
                f"[HOST_KV_SUMMARY][Iter {boundary_count}] "
                f"host_pages: total={hs.num_total_pages} free={hs.num_free_pages} "
                f"used={used} ({pct:.1f}%) "
                f"chunk_size={chunk_val} | {status_counts} | "
                f"per_seq_host_pages: min={hp_min} max={hp_max} avg={hp_avg:.0f}"
            )

    # Check watermark trigger for dynamic prefill switching
    watermark_triggered = check_host_kv_watermark_trigger()

    return PageBoundaryOutcome(
        decode_uuids, batch, new_async_task, new_load_uuids, new_load_local,
        new_load_global, timing, watermark_triggered,
    )


@dataclass(frozen=True)
class BoundaryFollowUpOutcome:
    page_table_verified_this_batch: bool


def verify_boundary_page_table(
    *,
    batch: list[int],
    gpu_manager: Any,
    local_indices_to_global_seq_ids: Callable[[list[int]], list[int]],
) -> BoundaryFollowUpOutcome:
    # Post-boundary: verify page table matches batch and fix if needed
    if batch and gpu_manager and gpu_manager.is_initialized and gpu_manager._gpu_page_table_manager:
        post_boundary_slot_order = list(gpu_manager._gpu_page_table_manager.slot_to_seq_id) if gpu_manager._gpu_page_table_manager.slot_to_seq_id else []
        post_boundary_batch_global_ids = local_indices_to_global_seq_ids(batch)

        if post_boundary_slot_order != post_boundary_batch_global_ids:
            # Fix: Rebuild page table to match batch
            gpu_manager.rebuild_page_table(post_boundary_batch_global_ids)

    # Page table is now verified for this batch
    _page_table_verified_this_batch = True
    return BoundaryFollowUpOutcome(page_table_verified_this_batch=_page_table_verified_this_batch)


_BOUNDARY_BREAK = "break"
_BOUNDARY_CONTINUE = "continue"
_BOUNDARY_FALL_THROUGH = "fall_through"


@dataclass(frozen=True)
class BoundaryDecisionOutcome:
    control: str
    decode_uuids: list[str]
    batch: list[int]
    pending_async_task: object | None
    pending_load_uuids: list[str]
    pending_load_local: list[int]
    pending_load_global: list[int]
    force_host_boundary: bool
    new_tokens: torch.Tensor


def decide_after_page_boundary(
    *,
    watermark_triggered: bool,
    timing: Any,
    decode_uuids: list[str],
    batch: list[int],
    pending_async_task: object | None,
    pending_load_uuids: list[str],
    pending_load_local: list[int],
    pending_load_global: list[int],
    gpu_manager: Any,
    force_host_boundary: bool,
    new_tokens: torch.Tensor,
    rank: int,
    global_batch_size: int,
    admission_queue: Any,
    global_batch: Any,
    host_kv_page_stats: Mapping[str, Any] | None,
    cumulative_decode_iterations: int,
    cumulative_decode_boundaries: int,
    wait_pending_kv_append_tasks: Callable[..., int],
    integrate_pending_async_load: Callable[..., tuple[list[str], list[int]]],
    put_sequences_on_hold: Callable[[list[str]], None],
    poll_admissions: Callable[[], bool],
    rebuild_page_table_for_batch: Callable[[list[int], Any], None],
    sync_decode_moe_rank_counts: Callable[..., int],
    rebuild_input_tokens: Callable[[list[int]], torch.Tensor],
    host_capacity_due_all_ranks: Callable[[list[int]], bool],
) -> BoundaryDecisionOutcome:
    """Apply post-boundary decisions and return the updated loop state."""
    # Check if watermark triggered - interrupt decode for prefill
    if watermark_triggered:
        # CRITICAL FIX: Wait for pending KV append tasks BEFORE going ON_HOLD!
        # Without this, KV data may not be fully written to host when sequences
        # are later resumed, causing KV corruption and gibberish output.
        num_waited = wait_pending_kv_append_tasks(sync_distributed_errors=True)
        if num_waited > 0:
            logging.info(
                f"[WATERMARK-KV-SYNC] Rank {rank}: Waited for {num_waited} pending KV append tasks "
                f"before putting sequences ON_HOLD"
            )

        # An in-flight boundary load must be integrated before the
        # hold: its rows are not in decode_uuids yet, but they
        # already hold GPU pages with registered shared-page keys.
        # Dropping them here strands those pages and the row's
        # next load trips the writable-page sharing guard
        # (cohort-fatal SCHED_INVARIANT).
        if pending_load_uuids:
            decode_uuids, batch = integrate_pending_async_load(
                pending_async_task, pending_load_uuids,
                pending_load_local, pending_load_global,
                decode_uuids, batch, gpu_manager,
            )
            pending_async_task = None
            pending_load_uuids = []
            pending_load_local = []
            pending_load_global = []

        logging.info(
            f"[WATERMARK] Rank {rank}: Decode interrupted - putting {len(decode_uuids)} "
            f"sequences ON_HOLD, will trigger prefill"
        )
        # Put all remaining sequences ON_HOLD
        put_sequences_on_hold(decode_uuids)
        # Exit decode loop - will return to generate() which will trigger prefill
        return BoundaryDecisionOutcome(
            control=_BOUNDARY_BREAK,
            decode_uuids=decode_uuids,
            batch=batch,
            pending_async_task=pending_async_task,
            pending_load_uuids=pending_load_uuids,
            pending_load_local=pending_load_local,
            pending_load_global=pending_load_global,
            force_host_boundary=force_host_boundary,
            new_tokens=new_tokens,
        )

    # Poll for new admissions at each page boundary.
    # New batches may have been submitted during decode — drain them
    # and break for prefill if QUEUEING sequences arrive.
    if admission_queue is not None:
        admitted = poll_admissions()
        if admitted and rank == 0:
            logging.info(
                f"[DECODE] Mid-decode admission at iter {cumulative_decode_iterations}, "
                f"total in batch: {len(global_batch)}"
            )
        has_q = global_batch.has_queueing()
        if BATCHGEN_MULTI_BATCH_DIAG and rank == 0 and has_q:
            num_q = len(global_batch.get_sequences_by_status(SequenceStatus.QUEUEING))
            logging.info(
                f"[MULTI_DIAG] has_queueing={has_q} num_q={num_q} "
                f"watermark={watermark_triggered} admitted={admitted}"
            )
        if has_q and watermark_triggered:
            if rank == 0:
                logging.info("[DECODE] Breaking for new batch prefill (watermark triggered)")
            return BoundaryDecisionOutcome(
                control=_BOUNDARY_BREAK,
                decode_uuids=decode_uuids,
                batch=batch,
                pending_async_task=pending_async_task,
                pending_load_uuids=pending_load_uuids,
                pending_load_local=pending_load_local,
                pending_load_global=pending_load_global,
                force_host_boundary=force_host_boundary,
                new_tokens=new_tokens,
            )

    # Detailed logging at every boundary (only rank 0)
    if rank == 0:
        # Get status counts
        # - in_decode: sequences currently in decode batch (IN_DECODE status)
        # - onhold: sequences paused with host KV (ON_HOLD status)
        # - prefilled: sequences prefilled but not yet decoding (PREFILLED status)
        # - host_kv_total: total sequences with host KV = prefilled + onhold + in_decode
        num_in_decode = timing.total_active
        num_onhold = len(global_batch.get_sequences_by_status(SequenceStatus.ON_HOLD))
        num_prefilled = timing.total_prefilled
        num_completed_total = timing.total_completed_cumulative
        num_host_kv_total = num_prefilled + num_onhold + num_in_decode

        # Get page stats if available
        page_info = ""
        if host_kv_page_stats:
            ps = host_kv_page_stats
            page_info = f" | Host KV: {ps['used']}/{ps['total']} pages ({ps['free_percent']}% free)"

        if BATCHGEN_CB_DEBUG:
            # Detailed timing log when debug is enabled
            logging.info(
                f"[Decode Interval {cumulative_decode_boundaries}] "
                f"iter={cumulative_decode_iterations}, "
                f"total={timing.total_ms:.1f}ms | "
                f"wait_kv={timing.wait_kv_append_ms:.1f}({timing.num_kv_append_tasks}), "
                f"wait_async={timing.wait_async_load_ms:.1f}, "
                f"finalize={timing.finalize_load_ms:.1f}, "
                f"sync_uuids={timing.sync_decode_uuids_ms:.1f}, "
                f"gather={timing.gather_ms:.1f}, "
                f"proc={timing.process_ms:.1f}, "
                f"ext={timing.extension_ms:.1f}, "
                f"load_sel={timing.load_select_ms:.1f}, "
                f"load_alloc={timing.load_alloc_ms:.1f}, "
                f"load_launch={timing.load_launch_ms:.1f}, "
                f"rebuild={timing.rebuild_ms:.1f}, "
                f"moe_buf={timing.moe_buffer_update_ms:.1f}, "
                f"barrier={timing.barrier_ms:.1f}ms | "
                f"STATUS: in_decode={num_in_decode}, onhold={num_onhold}, prefilled={num_prefilled}, "
                f"host_kv_total={num_host_kv_total}, completed={num_completed_total}/{global_batch_size}, "
                f"Δ completed={timing.num_completed}, loaded={timing.num_loaded}, onhold={timing.num_onhold}"
                f"{page_info}"
            )
        else:
            # Minimal log without timing details
            logging.info(
                f"[Decode {cumulative_decode_boundaries}] iter={cumulative_decode_iterations} | "
                f"STATUS: in_decode={num_in_decode}, onhold={num_onhold}, prefilled={num_prefilled}, "
                f"host_kv_total={num_host_kv_total}, completed={num_completed_total}/{global_batch_size}, "
                f"Δ completed={timing.num_completed}, loaded={timing.num_loaded}, onhold={timing.num_onhold}"
                f"{page_info}"
            )

    if not decode_uuids:
        # Check for pending loads
        if pending_load_uuids:
            decode_uuids, batch = integrate_pending_async_load(
                pending_async_task, pending_load_uuids,
                pending_load_local, pending_load_global,
                decode_uuids, batch, gpu_manager,
            )
            rebuild_page_table_for_batch(batch, gpu_manager)
            sync_decode_moe_rank_counts(
                batch,
                reason="post_pending_load_finalize",
            )

            if batch:
                new_tokens = rebuild_input_tokens(batch)

            pending_async_task = None
            pending_load_uuids = []
            pending_load_local = []
            pending_load_global = []

            if decode_uuids:
                force_host_boundary = host_capacity_due_all_ranks(batch)
                return BoundaryDecisionOutcome(
                    control=_BOUNDARY_CONTINUE,
                    decode_uuids=decode_uuids,
                    batch=batch,
                    pending_async_task=pending_async_task,
                    pending_load_uuids=pending_load_uuids,
                    pending_load_local=pending_load_local,
                    pending_load_global=pending_load_global,
                    force_host_boundary=force_host_boundary,
                    new_tokens=new_tokens,
                )
        return BoundaryDecisionOutcome(
            control=_BOUNDARY_BREAK,
            decode_uuids=decode_uuids,
            batch=batch,
            pending_async_task=pending_async_task,
            pending_load_uuids=pending_load_uuids,
            pending_load_local=pending_load_local,
            pending_load_global=pending_load_global,
            force_host_boundary=force_host_boundary,
            new_tokens=new_tokens,
        )

    # Newly loaded ON_HOLD/PREFILLED rows may have a reservation that
    # ends exactly at their current context.  Run the planner once more
    # before forward; the check is collective but boundary-rate, not
    # token-rate.
    force_host_boundary = host_capacity_due_all_ranks(batch)
    if force_host_boundary:
        return BoundaryDecisionOutcome(
            control=_BOUNDARY_CONTINUE,
            decode_uuids=decode_uuids,
            batch=batch,
            pending_async_task=pending_async_task,
            pending_load_uuids=pending_load_uuids,
            pending_load_local=pending_load_local,
            pending_load_global=pending_load_global,
            force_host_boundary=force_host_boundary,
            new_tokens=new_tokens,
        )

    new_tokens = rebuild_input_tokens(batch)
    # DEBUG: Log tokens rebuild after boundary
    if new_tokens.shape[0] != len(batch):
        logging.error(
            f"Rank {rank}: POST-BOUNDARY new_tokens mismatch! "
            f"batch_size={len(batch)}, new_tokens.shape={new_tokens.shape}"
        )

    return BoundaryDecisionOutcome(
        control=_BOUNDARY_FALL_THROUGH,
        decode_uuids=decode_uuids,
        batch=batch,
        pending_async_task=pending_async_task,
        pending_load_uuids=pending_load_uuids,
        pending_load_local=pending_load_local,
        pending_load_global=pending_load_global,
        force_host_boundary=force_host_boundary,
        new_tokens=new_tokens,
    )


@dataclass(frozen=True, slots=True)
class DecodeStepForwardMetadataOutcome:
    batch_sequences: list
    global_decode_sequences: list
    probe_mismatch_logged: bool


def prepare_decode_step_forward_metadata(
    *,
    rank: int,
    batch: List[int],
    decode_uuids: List[str],
    global_batch: Any,
    local_to_uuid_map: Any,
    debug_sequences_for_decode_uuids: Callable[[List[str]], list],
    read_decode_step_model_metadata: Callable[..., bool],
    probe_adapter: Any,
    probe_round_request: Any,
    probe_mismatch_logged: bool,
    decode_assert_enabled: bool,
) -> DecodeStepForwardMetadataOutcome:
    """Resolve per-step row lists, refresh step metadata, and check KV page bounds."""
    batch_sequences = (
        [global_batch.get_sequence(local_to_uuid_map[idx]) for idx in batch]
        if batch
        else []
    )
    global_decode_sequences = debug_sequences_for_decode_uuids(decode_uuids)
    probe_mismatch_logged = read_decode_step_model_metadata(
        global_decode_sequences,
        batch,
        probe_adapter,
        probe_round_request,
        probe_mismatch_logged,
    )
    if decode_assert_enabled and batch:
        for seq in batch_sequences:
            max_tokens = seq.gpu_pages_allocated * SequenceEntry.PAGE_SIZE
            if seq.current_context_length > max_tokens:
                logging.error(
                    f"DECODE_ASSERT FAIL rank={rank}: {seq.uuid[:8]} gid={seq.global_idx} "
                    f"ctx={seq.current_context_length} > max_tokens={max_tokens} "
                    f"(pages={seq.gpu_pages_allocated}, PAGE_SIZE={SequenceEntry.PAGE_SIZE}, "
                    f"prompt={seq.prompt_length}, orig_prompt={seq.original_prompt_length}, "
                    f"decoded={seq.decoded_length}, baseline={seq.reentry_decoded_baseline}, "
                    f"status={seq.status})"
                )
                raise RuntimeError(
                    f"cache_seqlens overrun: ctx={seq.current_context_length} > "
                    f"pages={seq.gpu_pages_allocated}×{SequenceEntry.PAGE_SIZE}="
                    f"{max_tokens} for {seq.uuid[:8]}"
                )
    return DecodeStepForwardMetadataOutcome(
        batch_sequences=batch_sequences,
        global_decode_sequences=global_decode_sequences,
        probe_mismatch_logged=probe_mismatch_logged,
    )


@dataclass(frozen=True, slots=True)
class DecodeStepReplayMetadataOutcome:
    new_tokens: Any
    page_table_verified_this_batch: bool


def prepare_decode_step_replay_metadata(
    *,
    rank: int,
    decode_group_idx: Any,
    local_iteration: int,
    batch: List[int],
    batch_sequences: list,
    new_tokens: Any,
    page_table_verified_this_batch: bool,
    gpu_manager: Any,
    multi_batch_diag: bool,
    rebind_decode_replay_model_metadata: Callable[..., Any],
) -> DecodeStepReplayMetadataOutcome:
    """Validate context lengths, log multi-batch diagnostics, and rebind replay metadata."""
    cache_seqlens = []
    max_ctx = 0
    if batch:
        for seq in batch_sequences:
            ctx_len = seq.current_context_length
            expected = seq.original_prompt_length + seq.decoded_length
            if ctx_len != expected:
                logging.error(
                    f"Rank {rank}: CTX MISMATCH {seq.uuid[:8]} gid={seq.global_idx}: "
                    f"ctx={ctx_len} expected={expected} (orig_prompt={seq.original_prompt_length}, "
                    f"prompt={seq.prompt_length}, decoded={seq.decoded_length})"
                )
                seq.log_event(
                    SeqEvent.CTX_MISMATCH,
                    rank,
                    f"ctx={ctx_len}, expected={expected}, prompt={seq.prompt_length}",
                )
                lifespan.dump_lifespan(seq.uuid, seq.global_idx, seq._lifespan_log, "CTX_MISMATCH")
                ctx_len = seq.repair_context_identity()
            cache_seqlens.append(ctx_len)

        max_ctx = max(cache_seqlens)

        if multi_batch_diag and rank == 0 and local_iteration <= 1:
            fresh = [
                (s.uuid[:8], s.decoded_length, ctx)
                for s, ctx in zip(batch_sequences, cache_seqlens)
                if s.decoded_length <= 1
            ]
            resumed = [
                (s.uuid[:8], s.decoded_length, ctx, s.gpu_pages_allocated)
                for s, ctx in zip(batch_sequences, cache_seqlens)
                if s.decoded_length > 1
            ]
            logging.info(
                f"[MULTI_DIAG] decode_group={decode_group_idx} iter={local_iteration}: "
                f"batch={len(batch)}, fresh={len(fresh)}, resumed={len(resumed)}, "
                f"max_ctx={max_ctx}"
            )
            for uid, dl, ctx in fresh[:5]:
                logging.info(f"[MULTI_DIAG]   FRESH: {uid} decoded={dl} cache_seqlen={ctx}")
            for uid, dl, ctx, pg in resumed[:5]:
                logging.info(
                    f"[MULTI_DIAG]   RESUMED: {uid} decoded={dl} cache_seqlen={ctx} gpu_pages={pg}"
                )

    new_tokens, page_table_verified_this_batch = rebind_decode_replay_model_metadata(
        batch_sequences,
        cache_seqlens,
        max_ctx,
        batch,
        new_tokens,
        page_table_verified_this_batch,
        gpu_manager,
    )
    return DecodeStepReplayMetadataOutcome(
        new_tokens=new_tokens,
        page_table_verified_this_batch=page_table_verified_this_batch,
    )


@dataclass(frozen=True, slots=True)
class DecodeStepKvAndProfilingOutcome:
    nsys_forward_idx: Any


def prepare_decode_step_kv_and_profiling(
    *,
    rank: int,
    local_iteration: int,
    cumulative_decode_iterations: int,
    batch: List[int],
    batch_sequences: list,
    gpu_manager: Any,
    graph_state: Any,
    live_max_rank_bsz: int,
    live_rank_counts: Any,
    install_decode_kv_append_callbacks: Callable[[List[int], list], None],
    glm5_whole_model_graph_current_bucket_missing: Callable[[], bool],
    log_glm5_graph_path_for_forward: Callable[..., None],
    nsys_decode_profile_begin_forward: Callable[..., Any],
) -> DecodeStepKvAndProfilingOutcome:
    """Install KV append callbacks, log decode graph path, and start forward profiling."""
    install_decode_kv_append_callbacks(batch, batch_sequences)
    if glm5_whole_model_graph_current_bucket_missing():
        logging.info(
            f"Rank {rank}: GLM-5 whole-model CUDA graph was not captured "
            "during decode configuration; using eager decode instead of "
            "capturing in the decode loop"
        )
        graph_state.glm5_whole_model_graph_capture_attempted_for_batch = True

    log_glm5_graph_path_for_forward(
        local_bsz=len(batch),
        max_rank_bsz=live_max_rank_bsz,
        rank_counts=live_rank_counts,
        gpu_manager=gpu_manager,
        decode_iter=cumulative_decode_iterations,
    )

    nsys_forward_idx = nsys_decode_profile_begin_forward(
        local_iteration=local_iteration,
        local_bsz=len(batch),
        max_rank_bsz=live_max_rank_bsz,
    )
    return DecodeStepKvAndProfilingOutcome(
        nsys_forward_idx=nsys_forward_idx,
    )


class DecodeModelStateBinder(Protocol):
    def _bind_decode_entry_model_state(
        self, gpu_manager, worker_view, scale_dict, past_key_states, past_value_states, batch
    ) -> None: ...

    def _rebind_decode_replay_model_metadata(
        self, batch_sequences, cache_seqlens, max_ctx, batch, new_tokens, page_table_verified, gpu_manager
    ): ...

    def _install_decode_kv_append_callbacks(self, batch, batch_sequences) -> None: ...

    def _read_decode_step_model_metadata(
        self, global_decode_sequences, batch, probe_adapter, probe_round_request, probe_mismatch_logged
    ) -> bool: ...

    def _read_decode_max_seqlen(self): ...
    def _read_decode_cur_batch(self): ...
    def _read_decode_cache_seqlens(self): ...
    def _read_decode_position_ids(self): ...
    def _read_decode_attention_mask(self): ...
    def _read_decode_kv_append_callbacks(self): ...
    def _read_decode_step_graph(self): ...
    def _teardown_decode_model_state(self) -> None: ...


class DecoupledGpuDecode:
    def run(
        self,
        worker: Any,
        binder: DecodeModelStateBinder,
        decode_uuids,
        batch,
        new_tokens,
        past_key_states=None,
        past_value_states=None,
        scale_dict=None,
        *,
        profile_capture: DecodeProfileCapture,
    ):
        # The moved loop body is kept VERBATIM from batchgen_worker.py:
        # several suites pin its source text (``self._graph.cuda_graph_manager
        # .replay``, the [COMPLETED_ROW_SKIP] block, statement order), and the
        # S4b move proof diffs the body against the rb4 baseline. Rebinding
        # ``self`` to the worker preserves every pinned spelling; the engine
        # instance itself is stateless on purpose (phase transitions rebind
        # model/KV handles between rounds, so nothing may be cached here).
        self = worker
        # Setup
        gpu_manager = self.gpu_paged_kv_cache_manager
        if gpu_manager is None:
            gpu_manager = getattr(self.core_engine, "gpu_paged_kv_manager", None)
        
        worker_view = getattr(self.core_engine, "host_paged_kv_worker_view", None)
        
        binder._bind_decode_entry_model_state(
            gpu_manager,
            worker_view,
            scale_dict,
            past_key_states,
            past_value_states,
            batch,
        )

        # Async state
        self._pending_kv_append_tasks = []
        self._pending_kv_append_tensors = []
        _prep_out = prepare_decode_round(
            batch=batch,
            local_to_uuid_map=self._local_to_uuid_map,
            sequences_with_gpu_kv=self._sequences_with_gpu_kv,
        )
        pending_async_task = _prep_out.pending_async_task
        pending_load_uuids = _prep_out.pending_load_uuids
        pending_load_local = _prep_out.pending_load_local
        pending_load_global = _prep_out.pending_load_global

        # Use cumulative counters that persist across prefill/decode switches
        # Initialize instance vars if not present (shouldn't happen, but safety)
        if not hasattr(worker, '_cumulative_decode_iterations'):
            self._cumulative_decode_iterations = 0
        if not hasattr(worker, '_cumulative_decode_boundaries'):
            self._cumulative_decode_boundaries = 0
        if not hasattr(worker, '_cumulative_boundary_ms'):
            self._cumulative_boundary_ms = 0.0
        if not hasattr(worker, '_cumulative_forward_ms'):
            self._cumulative_forward_ms = 0.0

        # Device-memory query for the heartbeat's dev_mem fields: one
        # cudaMemGetInfo per throttled line, never per step, and no query at
        # all without a device (the fields then say so).
        _dev_mem_query = (
            (lambda: torch.cuda.mem_get_info(self.torch_device))
            if torch.cuda.is_available()
            else None
        )

        _obs_out = initialize_decode_round_observability(
            rank=self.rank,
            batch=batch,
            global_batch=self.global_batch,
            cumulative_decode_iterations=self._cumulative_decode_iterations,
            cumulative_decode_boundaries=self._cumulative_decode_boundaries,
            cumulative_boundary_ms=self._cumulative_boundary_ms,
            cumulative_forward_ms=self._cumulative_forward_ms,
            host_capacity_due_all_ranks=self._host_capacity_due_all_ranks,
            sync_decode_moe_rank_counts=self._sync_decode_moe_rank_counts,
            model_parameters=self.model.parameters,
            torch_device=self.torch_device,
            device_memory_query=_dev_mem_query,
            step_counters=getattr(worker, "_step_counters", None),
            probe=getattr(worker, "_criticality_probe", None),
            probe_adapter=self._graph.cuda_graph_adapter,
            probe_round_request=getattr(worker, "_criticality_probe_request", None),
            read_decode_step_graph=binder._read_decode_step_graph,
        )
        self._decode_tokens_unread = False
        self._step_counters = _obs_out.step_counters
        local_iteration = _obs_out.local_iteration
        last_boundary = _obs_out.last_boundary
        global_batch_size = _obs_out.global_batch_size
        force_host_boundary = _obs_out.force_host_boundary
        _page_table_verified_this_batch = _obs_out.page_table_verified_this_batch
        _new_tokens_pinned = _obs_out.new_tokens_pinned
        _new_tokens_ready = _obs_out.new_tokens_ready
        _deferred_readback = _obs_out.deferred_readback
        _readback_ring = _obs_out.readback_ring
        _pending_step = _obs_out.pending_step
        _bad_rows_drain_due = _obs_out.bad_rows_drain_due
        _sampling_residency = _obs_out.sampling_residency
        _hb_last_time = _obs_out.heartbeat_last_time
        _hb_tokens = _obs_out.heartbeat_tokens
        _dev_mem_query = _obs_out.device_memory_query
        _step_counters = _obs_out.step_counters
        _hkv_last_time = _obs_out.hkv_last_time
        _step_split = _obs_out.step_split
        _fwd_ring = _obs_out.forward_event_ring
        _probe = _obs_out.probe
        _probe_adapter = _obs_out.probe_adapter
        _probe_round_request = _obs_out.probe_round_request
        _probe_mismatch_logged = _obs_out.probe_mismatch_logged
        _decode_step_graph = _obs_out.decode_step_graph

        # Main decode loop — enable decode watchdog for monitoring
        self.enable_decode_watchdog()
        while decode_uuids:
            # --- Decode-step teardown boundary (top of step) ---
            # The second of this loop's two flag tests.  The one after the token
            # readback below catches a rank the abort just freed; this one
            # catches the ordinary case where teardown began between steps, so
            # the step never issues any work at all.  See the post-readback
            # check for why neither may break out of this loop, and for why the
            # in-flight local work is quiesced on the way out.
            if self._cohort_shutdown_requested():
                self._cohort_shutdown_observed = True
                self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                return decode_uuids, batch

            _sc_out = advance_decode_step_counts(
                local_iteration=local_iteration,
                cumulative_decode_iterations=self._cumulative_decode_iterations,
            )
            local_iteration = _sc_out.local_iteration
            self._cumulative_decode_iterations = _sc_out.cumulative_decode_iterations

            # Feed watchdogs to prevent timeout during long decoding
            self.feed_watchdog()
            self.feed_decode_watchdog()

            # Step counters: field bumps and one time compare per step; the
            # event payload is built only when its interval has elapsed.
            _hb_out = record_decode_step_heartbeat(
                rank=self.rank,
                cumulative_decode_iterations=self._cumulative_decode_iterations,
                decode_uuids=decode_uuids,
                global_batch=self.global_batch,
                step_counters=_step_counters,
                heartbeat_last_time=_hb_last_time,
                heartbeat_tokens=_hb_tokens,
                step_split=_step_split,
                forward_event_ring=_fwd_ring,
                pending_step=_pending_step,
                bad_rows_drain_due=_bad_rows_drain_due,
                sampling_residency=_sampling_residency,
                profile_log_suffix=profile_capture.log_suffix,
                device_memory_query=_dev_mem_query,
                warn_sampling_bad_rows=self._warn_sampling_bad_rows,
            )
            _hb_last_time = _hb_out.heartbeat_last_time
            _hb_tokens = _hb_out.heartbeat_tokens
            _step_split = _hb_out.step_split
            _bad_rows_drain_due = _hb_out.bad_rows_drain_due

            _hkv_out = record_host_kv_health(
                local_rank=self.local_rank,
                hkv_last_time=_hkv_last_time,
                log_host_kv_health=self._log_host_kv_health,
            )
            _hkv_last_time = _hkv_out.hkv_last_time

            # Page boundary check - use DECISION_INTERVAL (configurable via BATCHGEN_DECISION_FREQUENCY_PAGES)
            if force_host_boundary or local_iteration - last_boundary >= self.DECISION_INTERVAL:
                # [DEFERRED_READBACK_BOUNDARY_DRAIN] Every boundary decision
                # (completion, eviction, loads, watermark, loop exit) reads stop
                # state, so the deferred step is fully consumed first -- on
                # every rank, at the same step, which keeps the boundary in DP
                # lockstep. Nothing is enqueued behind it, so the drain may end
                # in the usual device-wide sync.
                if _pending_step is not None:
                    _finish = self._finish_deferred_decode_step(
                        _pending_step, _readback_ring, overlapped=False
                    )
                    _pending_step = None
                    if _finish != _DECODE_WAIT_COMPLETED:
                        self._cohort_shutdown_observed = True
                        self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                        return decode_uuids, batch
                    if _bad_rows_drain_due:
                        _bad_rows_drain_due = False
                        self._warn_sampling_bad_rows(_sampling_residency)
                last_boundary = local_iteration
                force_host_boundary = False

                (decode_uuids, batch,
                 pending_async_task, pending_load_uuids,
                 pending_load_local, pending_load_global,
                 timing, watermark_triggered) = self._page_boundary_fast(
                    decode_uuids, batch, gpu_manager,
                    pending_async_task, pending_load_uuids,
                    pending_load_local, pending_load_global
                )
                # `batch` has been rebound to a new ordered row list; anything
                # keyed to the previous rows (the resident sampling tensors) is
                # now stale.
                self._bump_decode_row_epoch()

                self._cumulative_boundary_ms += timing.total_ms
                self._cumulative_decode_boundaries += 1

                # Batch may have changed - need to verify page table
                _page_table_verified_this_batch = False

                _follow_up_out = verify_boundary_page_table(
                    batch=batch,
                    gpu_manager=gpu_manager,
                    local_indices_to_global_seq_ids=self._local_indices_to_global_seq_ids,
                )
                _page_table_verified_this_batch = _follow_up_out.page_table_verified_this_batch

                _decision = decide_after_page_boundary(
                    watermark_triggered=watermark_triggered,
                    timing=timing,
                    decode_uuids=decode_uuids,
                    batch=batch,
                    pending_async_task=pending_async_task,
                    pending_load_uuids=pending_load_uuids,
                    pending_load_local=pending_load_local,
                    pending_load_global=pending_load_global,
                    gpu_manager=gpu_manager,
                    force_host_boundary=force_host_boundary,
                    new_tokens=new_tokens,
                    rank=self.rank,
                    global_batch_size=global_batch_size,
                    admission_queue=self._admission_queue,
                    global_batch=self.global_batch,
                    host_kv_page_stats=getattr(self, "_host_kv_page_stats", None),
                    cumulative_decode_iterations=self._cumulative_decode_iterations,
                    cumulative_decode_boundaries=self._cumulative_decode_boundaries,
                    wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
                    integrate_pending_async_load=self._integrate_pending_async_load,
                    put_sequences_on_hold=self._put_sequences_on_hold,
                    poll_admissions=self._poll_admissions,
                    rebuild_page_table_for_batch=self._rebuild_page_table_for_batch,
                    sync_decode_moe_rank_counts=self._sync_decode_moe_rank_counts,
                    rebuild_input_tokens=self._rebuild_input_tokens,
                    host_capacity_due_all_ranks=self._host_capacity_due_all_ranks,
                )
                decode_uuids = _decision.decode_uuids
                batch = _decision.batch
                pending_async_task = _decision.pending_async_task
                pending_load_uuids = _decision.pending_load_uuids
                pending_load_local = _decision.pending_load_local
                pending_load_global = _decision.pending_load_global
                force_host_boundary = _decision.force_host_boundary
                new_tokens = _decision.new_tokens
                _control = _decision.control
                del _decision
                if _control == _BOUNDARY_BREAK:
                    break
                if _control == _BOUNDARY_CONTINUE:
                    continue

            # Forward pass
            forward_start = time.perf_counter()

            _step_prep = prepare_decode_step_forward_metadata(
                rank=self.rank,
                batch=batch,
                decode_uuids=decode_uuids,
                global_batch=self.global_batch if batch else None,
                local_to_uuid_map=self._local_to_uuid_map if batch else None,
                debug_sequences_for_decode_uuids=self._debug_sequences_for_decode_uuids,
                read_decode_step_model_metadata=binder._read_decode_step_model_metadata,
                probe_adapter=_probe_adapter,
                probe_round_request=_probe_round_request,
                probe_mismatch_logged=_probe_mismatch_logged,
                decode_assert_enabled=BATCHGEN_DECODE_ASSERT,
            )
            batch_sequences = _step_prep.batch_sequences
            _probe_mismatch_logged = _step_prep.probe_mismatch_logged
            del _step_prep

            _split_t0 = time.perf_counter()
            # Start marker of this step's device forward+sample time. Takes a
            # free ring slot or skips timing this step; never waits.
            _fwd_slot = _fwd_ring.begin(torch.cuda.current_stream(self.torch_device))
            # Probe level of this step; stays None unless the graph replays.
            _probe_tag = None
            with torch.inference_mode():
                _replay_prep = prepare_decode_step_replay_metadata(
                    rank=self.rank,
                    decode_group_idx=self._decode_group_idx,
                    local_iteration=local_iteration,
                    batch=batch,
                    batch_sequences=batch_sequences,
                    new_tokens=new_tokens,
                    page_table_verified_this_batch=_page_table_verified_this_batch,
                    gpu_manager=gpu_manager,
                    multi_batch_diag=BATCHGEN_MULTI_BATCH_DIAG,
                    rebind_decode_replay_model_metadata=binder._rebind_decode_replay_model_metadata,
                )
                new_tokens = _replay_prep.new_tokens
                _page_table_verified_this_batch = _replay_prep.page_table_verified_this_batch
                del _replay_prep

                # Empty-local-row ranks still participate in MoE / CUDA-graph
                # collectives, so ensure synced rank counts are fresh before
                # callbacks, logging, and forward dispatch.
                if (
                    self._graph.whole_model_graph
                    or self._glm5_whole_model_graph_requested_for_current_batch()
                ):
                    _all_rank_counts = getattr(self, "_current_decode_rank_token_counts", None)
                    _cached_local_bsz = int(getattr(self, "_current_decode_local_batch_size", -1))
                    _max_bs = int(getattr(self, "_current_decode_max_rank_batch_size", 0) or 0)
                    if _all_rank_counts is None or _max_bs <= 0 or _cached_local_bsz != len(batch):
                        _max_bs = self._sync_decode_moe_rank_counts(
                            batch,
                            reason="decode_step_batch_change",
                        )
                        _all_rank_counts = getattr(self, "_current_decode_rank_token_counts", None)
                    _max_bs = max(int(_max_bs), 1)
                else:
                    _max_bs = max(len(batch), 1)
                    _all_rank_counts = None

                _post_prep = prepare_decode_step_kv_and_profiling(
                    rank=self.rank,
                    local_iteration=local_iteration,
                    cumulative_decode_iterations=self._cumulative_decode_iterations,
                    batch=batch,
                    batch_sequences=batch_sequences,
                    gpu_manager=gpu_manager,
                    graph_state=self._graph,
                    live_max_rank_bsz=int(getattr(self, "_current_decode_max_rank_batch_size", 0) or 0),
                    live_rank_counts=getattr(self, "_current_decode_rank_token_counts", None),
                    install_decode_kv_append_callbacks=binder._install_decode_kv_append_callbacks,
                    glm5_whole_model_graph_current_bucket_missing=(
                        self._glm5_whole_model_graph_current_bucket_missing
                    ),
                    log_glm5_graph_path_for_forward=self._log_glm5_graph_path_for_forward,
                    nsys_decode_profile_begin_forward=self._nsys_decode_profile_begin_forward,
                )
                _nsys_forward_idx = _post_prep.nsys_forward_idx
                del _post_prep

                # Forward
                # Phase C: layer-graph mode retired. The whole-model graph
                # composes per-layer captures internally; no separate
                # layer-graph dispatch is needed.

                # Decode admission is bounded by the per-rank decode width and
                # the bucket ladder is derived to cover it, so on a graph
                # deployment no step is wider than the top bucket; one that is
                # fails loud here instead of running eager.
                self._assert_decode_step_within_graph_buckets(_max_bs)
                _glm5_whole_graph_active = bool(
                    self._graph.glm5_whole_model_graph
                    and self._graph.cuda_graph_manager is not None
                )
                if _glm5_whole_graph_active:
                    _glm5_whole_bucket = self._graph.whole_model_bucketing.get_padded_size(_max_bs)
                    # An all_short capture never runs indexer scoring, so a
                    # step whose longest context exceeds index_topk must NOT
                    # replay it: top-k selection would be silently skipped.
                    # Leaving the graph here either falls back to eager
                    # (correct top-k) or, under a required graph, raises
                    # below with reason=all_short_exceeded.
                    _glm5_all_short_exceeded = bool(
                        self._graph.glm5_whole_model_all_short
                        and int(self._graph.glm5_whole_model_index_topk or 0)
                        and binder._read_decode_max_seqlen()
                        > int(self._graph.glm5_whole_model_index_topk)
                    )
                    _glm5_whole_graph_active = (
                        not _glm5_all_short_exceeded
                        and _glm5_whole_bucket not in self._graph.glm5_whole_model_graph_failed_buckets
                        and self._graph.cuda_graph_manager.has_bucket_for_all_segments(_max_bs)
                        and binder._read_decode_max_seqlen() <= int(getattr(self._graph.whole_model_segment, "max_seqlen", 0))
                        and self._glm5_whole_model_graph_capture_signature(_glm5_whole_bucket) == self._graph.glm5_whole_model_graph_signature
                    )
                if (
                    self._glm5_whole_model_graph_requested_for_current_batch()
                    and not _glm5_whole_graph_active
                ):
                    _, _required_bucket, _required_reason = self._glm5_whole_graph_path_state(_max_bs)
                    if _required_reason in self._WHOLE_GRAPH_EAGER_SERVABLE_REASONS:
                        # A step longer than the captured span runs eager --
                        # correct, just slower. Every rank evaluates this from
                        # the globally-synced `_max_bs` and its own identical
                        # span, so all ranks take this branch together and the
                        # graph's baked NCCL ops stay matched.
                        self._warn_decode_graph_span_exceeded(
                            binder._read_decode_max_seqlen(),
                            int(getattr(self._graph.whole_model_segment, "max_seqlen", 0) or 0),
                        )
                    else:
                        raise RuntimeError(
                            "GLM-5 whole-model CUDA graph was required but no replayable "
                            "whole-model graph is available for this decode step "
                            f"(bucket={_required_bucket}, reason={_required_reason})"
                        )
                _use_graph = (
                    self._graph.whole_model_graph
                    and self._graph.cuda_graph_manager is not None
                    and (
                        not self._graph.glm5_whole_model_graph
                        or _glm5_whole_graph_active
                    )
                )
                if _use_graph:
                    _glm5_whole_compare = bool(
                        self._graph.glm5_whole_model_graph
                        and self._glm5_whole_model_graph_compare_requested_for_current_batch()
                    )
                    _glm5_whole_timing = bool(
                        self._graph.glm5_whole_model_graph
                        and self._glm5_whole_model_graph_timing_requested_for_current_batch()
                    )
                    _glm5_whole_timing_items = {}
                    _glm5_skip_graph_kv_offload = False
                    # Whole-model CUDA graph replay.
                    # CRITICAL: Use _max_bs (globally-synced max batch size) for bucket
                    # computation, NOT local len(batch). The graph has NCCL all_reduce
                    # baked inside — all ranks MUST replay the same bucket's graph,
                    # otherwise mismatched NCCL ops cause deadlock.
                    batch_size = len(batch)
                    bucket = self._graph.whole_model_bucketing.get_padded_size(_max_bs)
                    # An adapter, when present, routes the GLM-5 whole-model replay
                    # (the Phase-B dual gate is retired: it was always on).
                    # K2.5 always routes whole-model replay through the adapter
                    # (no legacy non-adapter K2.5 whole-model path exists).
                    _k25_whole_active = self._graph.k25_whole_model_graph
                    _adapter_dual_active = (
                        self._graph.cuda_graph_adapter is not None
                        and (
                            _k25_whole_active
                            or self._graph.glm5_whole_model_graph
                        )
                    )
                    _wm_seg_name = self._decode_whole_model_segment_name()
                    _adapter_decision = None
                    _adapter_batch_state = None
                    if _adapter_dual_active:
                        _adapter_batch_state = self._graph.make_batch_state(
                            local_bsz=batch_size,
                            max_rank_bsz=_max_bs,
                            rank_token_counts=_all_rank_counts,
                            cache_seqlens=binder._read_decode_cache_seqlens(),
                            position_ids=binder._read_decode_position_ids(),
                            max_seqlen=binder._read_decode_max_seqlen(),
                            cur_batch_sequence_ids=binder._read_decode_cur_batch(),
                            gpu_kv_manager=gpu_manager,
                            decode_iter=0,
                            input_ids=new_tokens,
                            device=self.torch_device,
                        )
                        _adapter_decision = self._graph.cuda_graph_adapter.eligibility(_adapter_batch_state)
                        if _adapter_decision.mode.value != "whole_model":
                            logging.info(
                                "Phase B: adapter eligibility=%s/%s; using legacy path for parity",
                                _adapter_decision.mode.value, _adapter_decision.reason,
                            )
                            _adapter_dual_active = False
                    if _adapter_dual_active:
                        # ADAPTER PATH (Phase B dual gate)
                        replay_inputs = self._graph.cuda_graph_adapter.prepare_replay_inputs(
                            decision=_adapter_decision,
                            batch_state=_adapter_batch_state,
                            segment_name=_wm_seg_name,
                        )
                        # Delay-table update for this step's level: an async copy
                        # on this stream, ahead of the replay that reads it.
                        if _probe is not None:
                            _probe_tag = _probe.before_replay(local_iteration)
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_replay_start = time.perf_counter()
                        graph_out = self._graph.cuda_graph_manager.replay(
                            _wm_seg_name, _max_bs, **replay_inputs,
                        )
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_whole_timing_items["replay_ms"] = (
                                time.perf_counter() - _glm5_replay_start
                            ) * 1000.0
                        # K2.5 whole-model eager-vs-graph compare via the standard
                        # model-agnostic facility (observability-only; does NOT change
                        # token selection). GLM-5 keeps its own bespoke compare block
                        # below; this path serves any adapter that has no such block.
                        if _k25_whole_active:
                            _dbg = self._graph.cuda_graph_adapter.debug_options(_adapter_batch_state)
                            if _dbg.compare_against_eager:
                                # graph_out has padded bucket rows; the eager reference
                                # produces local_bsz (=batch_size) rows. Slice to align.
                                # Graph probe keys are `probe_layer_<NNN>_hidden`; the
                                # eager reference uses `hidden_states_layer_<i>` — remap
                                # so the diff aligns by key.
                                _graph_cmp = {}
                                for _k, _v in graph_out.items():
                                    _vs = _v[:batch_size]
                                    if _k.startswith("probe_layer_") and _k.endswith("_hidden"):
                                        _idx = int(_k[len("probe_layer_"):-len("_hidden")])
                                        _graph_cmp[f"hidden_states_layer_{_idx}"] = _vs
                                    else:
                                        _graph_cmp[_k] = _vs
                                _report = self._graph.compare_decode_outputs(
                                    adapter=self._graph.cuda_graph_adapter,
                                    decision=_adapter_decision,
                                    batch_state=_adapter_batch_state,
                                    segment_name=_wm_seg_name,
                                    captured_inputs=replay_inputs,
                                    graph_outputs=_graph_cmp,
                                    probe_layers=_dbg.probe_layers,
                                    atol=_dbg.compare_atol,
                                    rtol=_dbg.compare_rtol,
                                    fail_on_mismatch=_dbg.fail_on_mismatch,
                                )
                                _log = logging.info if _report.passed else logging.error
                                _log(
                                    "[K25_WHOLE_GRAPH_COMPARE] rank=%s bucket=%s batch=%s "
                                    "status=%s max_abs=%.6g max_rel=%.6g mismatched=%s "
                                    "probes=%s",
                                    self.rank, _adapter_decision.bucket, batch_size,
                                    "OK" if _report.passed else "MISMATCH",
                                    _report.max_abs, _report.max_rel,
                                    _report.mismatched_keys, _report.probe_results,
                                )
                    elif self._graph.glm5_whole_model_graph:
                        primary_manager = getattr(gpu_manager, "primary", gpu_manager)
                        aux_manager = getattr(
                            gpu_manager,
                            "auxiliary",
                            getattr(self.core_engine, "gpu_paged_kv_manager_aux", None),
                        )
                        if aux_manager is None:
                            raise RuntimeError("GLM-5 whole-model graph replay requires auxiliary GPU KV manager")
                        graph_inputs = self._prepare_glm5_layer_graph_inputs(
                            local_bsz=batch_size,
                            bucket=bucket,
                            gpu_manager=gpu_manager,
                            graph_max_seqlen_override=int(getattr(self._graph.whole_model_segment, "max_seqlen", 0) or 0),
                        )
                        # Delay-table update for this step's level: an async copy
                        # on this stream, ahead of the replay that reads it.
                        if _probe is not None:
                            _probe_tag = _probe.before_replay(local_iteration)
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_replay_start = time.perf_counter()
                        graph_out = self._graph.cuda_graph_manager.replay(
                            "glm5_whole_model", _max_bs,
                            input_ids=new_tokens[:batch_size],
                            cache_seqlens=graph_inputs["cache_seqlens"],
                            position_ids=graph_inputs["position_ids"],
                            primary_slot_indices=graph_inputs["primary_slot_indices"],
                            aux_slot_indices=graph_inputs["aux_slot_indices"],
                            rank_token_counts=_all_rank_counts,
                            num_valid_tokens=graph_inputs["num_valid_tokens"],
                        )
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_whole_timing_items["replay_ms"] = (
                                time.perf_counter() - _glm5_replay_start
                            ) * 1000.0
                    else:
                        # A rank with no decode rows (it may never have built an
                        # active page table) passes zero-row inputs and replays
                        # the same bucket as an all-padding batch, so the in-graph
                        # MoE collectives still line up across ranks.
                        _pt_mgr = gpu_manager._gpu_page_table_manager
                        pt_slice, slot_slice = self._whole_model_replay_page_inputs(
                            active_page_table=_pt_mgr.gpu_table,
                            slot_index_tensor=_pt_mgr._slot_index_tensor,
                            batch_size=batch_size,
                            max_pages_per_seq=self._graph.whole_model_segment.max_pages_per_seq,
                            device=self.torch_device,
                        )
                        graph_out = self._graph.cuda_graph_manager.replay(
                            "whole_model", bucket,
                            input_ids=new_tokens,
                            cache_seqlens=binder._read_decode_cache_seqlens()[:batch_size],
                            page_table=pt_slice,
                            slot_indices=slot_slice,
                        )

                    logits = graph_out["logits"][:batch_size]
                    graph_hidden_states = graph_out.get("hidden_states")
                    if graph_hidden_states is not None:
                        graph_hidden_states = graph_hidden_states[:batch_size]
                    if _glm5_whole_compare:
                        graph_probe_hidden_states = {
                            key: value[:batch_size]
                            for key, value in graph_out.items()
                            if key.startswith("probe_layer_")
                        }
                        # Library greedy entry (token-identical: the fp32
                        # upcast inside preserves lm_head-dtype ordering
                        # exactly, so argmax matches the former bare call).
                        graph_tokens_for_compare = greedy_decode(logits)
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_eager_start = time.perf_counter()
                        with self._glm5_force_segmented_graph_eager():
                            if getattr(self._graph.whole_model_segment, "compare_probe_layers", ()):
                                eager_probe_outputs = self._graph.whole_model_segment.run_model_with_probes(
                                    input_ids=new_tokens,
                                    attention_mask=binder._read_decode_attention_mask(),
                                    position_ids=binder._read_decode_position_ids(),
                                    use_layer_segments=False,
                                )
                                eager_hidden_states = eager_probe_outputs["hidden_states"]
                                eager_logits = eager_probe_outputs["logits"]
                                eager_probe_hidden_states = {
                                    key: value
                                    for key, value in eager_probe_outputs.items()
                                    if key.startswith("probe_layer_")
                                }
                            else:
                                eager_model_outputs = self.model.model(
                                    input_ids=new_tokens,
                                    attention_mask=binder._read_decode_attention_mask(),
                                    position_ids=binder._read_decode_position_ids(),
                                    use_cache=False,
                                )
                                eager_hidden_states = eager_model_outputs[0][:, -1, :]
                                eager_logits = self.model.lm_head(eager_model_outputs[0])[:, -1, :]
                                eager_probe_hidden_states = {}
                        if _glm5_whole_timing:
                            torch.cuda.synchronize(self.torch_device)
                            _glm5_whole_timing_items["eager_ms"] = (
                                time.perf_counter() - _glm5_eager_start
                            ) * 1000.0
                        eager_tokens_for_compare = greedy_decode(eager_logits)
                        new_tokens_out = self._select_tokens(eager_logits, batch_sequences)
                        compare = self._compare_glm5_whole_model_graph_logits(
                            eager_logits=eager_logits,
                            graph_logits=logits,
                            eager_hidden_states=eager_hidden_states,
                            graph_hidden_states=graph_hidden_states,
                            eager_probe_hidden_states=eager_probe_hidden_states,
                            graph_probe_hidden_states=graph_probe_hidden_states,
                            eager_tokens=eager_tokens_for_compare,
                            graph_tokens=graph_tokens_for_compare,
                        )
                        _log = logging.info if compare["ok"] else logging.error
                        _log(
                            "[GLM5_WHOLE_GRAPH_COMPARE] rank=%s bucket=%s batch=%s status=%s "
                            "max_abs=%.6g mean_abs=%.6g hidden_max_abs=%.6g "
                            "hidden_mean_abs=%.6g probe_first_mismatch=%s "
                            "probe_max_abs=%.6g probe_mean_abs=%.6g "
                            "argmax_mismatch=%s token_mismatch=%s",
                            self.rank,
                            bucket,
                            batch_size,
                            "OK" if compare["ok"] else "MISMATCH",
                            compare["max_abs"],
                            compare["mean_abs"],
                            compare["hidden_max_abs"],
                            compare["hidden_mean_abs"],
                            compare["probe_first_mismatch"],
                            compare["probe_max_abs"],
                            compare["probe_mean_abs"],
                            compare["argmax_mismatch"],
                            compare["token_mismatch"],
                        )
                        if not compare["ok"] and self._glm5_whole_model_graph_compare_fail_on_mismatch():
                            raise RuntimeError(f"GLM-5 whole-model CUDA graph compare mismatch: {compare}")
                        _glm5_skip_graph_kv_offload = True
                    else:
                        new_tokens_out = self._select_tokens(
                            logits,
                            batch_sequences,
                            residency=_sampling_residency,
                            batch_rows=batch,
                        )

                    if not _glm5_skip_graph_kv_offload and _adapter_dual_active:
                        # Phase B: adapter owns post-graph KV staging (audit §A finding #6:
                        # contiguous-only clone path; no per-layer fallback branch).
                        if _glm5_whole_timing:
                            _glm5_offload_start = time.perf_counter()
                        self._graph.cuda_graph_adapter.stage_post_graph_kv(
                            decision=_adapter_decision,
                            batch_state=_adapter_batch_state,
                            graph_outputs=graph_out,
                        )
                        if _glm5_whole_timing:
                            _glm5_whole_timing_items["offload_callback_ms"] = (
                                time.perf_counter() - _glm5_offload_start
                            ) * 1000.0
                    elif not _glm5_skip_graph_kv_offload:
                        if _glm5_whole_timing:
                            _glm5_offload_start = time.perf_counter()
                        # Fire KV host offload callbacks for all layers.
                        # KV buffers are static-address tensors written inside the graph.
                        # Stage primary and aux as two contiguous clones before async
                        # D2H; cloning per layer adds 156 small GPU copies per decode
                        # token on GLM-5 and dominates the whole-graph replay overhead.
                        kv_cb, aux_cb = binder._read_decode_kv_append_callbacks()
                        wm_seg = self._graph.whole_model_segment
                        if (
                            batch_size > 0
                            and kv_cb is not None
                            and wm_seg is not None
                            and wm_seg._kv_buffers is not None
                        ):
                            primary_stage = None
                            primary_key_buffer = getattr(wm_seg, "_kv_key_buffer", None)
                            if primary_key_buffer is not None:
                                primary_stage = primary_key_buffer[:, :batch_size].clone()
                            for layer_idx in range(wm_seg.num_layers):
                                kv_buf = wm_seg._kv_buffers[layer_idx]
                                # K2.5 MLA has no separate V cache — pass None for v_tensor
                                v_buf = kv_buf.get("value")
                                v_clone = v_buf[:batch_size].clone() if v_buf is not None and v_buf.numel() > 0 and not getattr(wm_seg, '_no_v_cache', False) else None
                                k_tensor = (
                                    primary_stage[layer_idx]
                                    if primary_stage is not None
                                    else kv_buf["key"][:batch_size].clone()
                                )
                                kv_cb(
                                    layer_idx,
                                    k_tensor,
                                    v_clone,
                                )
                        aux_buffers = getattr(wm_seg, "_aux_kv_buffers", None) if wm_seg is not None else None
                        if batch_size > 0 and aux_cb is not None and aux_buffers is not None:
                            aux_stage = None
                            aux_key_buffer = getattr(wm_seg, "_aux_kv_key_buffer", None)
                            if aux_key_buffer is not None:
                                aux_stage = aux_key_buffer[:, :batch_size].clone()
                            for layer_idx in range(wm_seg.num_layers):
                                aux_cb(
                                    layer_idx,
                                    aux_stage[layer_idx]
                                    if aux_stage is not None
                                    else aux_buffers[layer_idx]["key"][:batch_size].clone(),
                                    None,
                                )
                        if _glm5_whole_timing:
                            _glm5_whole_timing_items["offload_callback_ms"] = (
                                time.perf_counter() - _glm5_offload_start
                            ) * 1000.0
                    if _glm5_whole_timing:
                        logging.info(
                            "[GLM5_WHOLE_GRAPH_TIMING] rank=%s bucket=%s batch=%s replay_ms=%.3f "
                            "eager_ms=%.3f offload_callback_ms=%.3f compare=%s",
                            self.rank,
                            bucket,
                            batch_size,
                            _glm5_whole_timing_items.get("replay_ms", -1.0),
                            _glm5_whole_timing_items.get("eager_ms", -1.0),
                            _glm5_whole_timing_items.get("offload_callback_ms", -1.0),
                            _glm5_whole_compare,
                        )
                else:
                    # Model-policy whole-graph replay, per-layer graph, or
                    # eager forward.
                    # CRITICAL: Pass position_ids to model to ensure correct RoPE positioning during decode.
                    # Without this, the model generates position_ids = [[0]] for all decode steps,
                    # causing RoPE to be applied at position 0 instead of the actual token position.
                    # Graph replays stream nothing; an eager step is one
                    # weight pass and carries the next step's while decode runs.
                    self._weight_passes.begin(carry=True)
                    _wm_step_armed = (
                        _decode_step_graph is not None
                        and _decode_step_graph.begin_decode_step(new_tokens)
                    )
                    try:
                        if _wm_step_armed:
                            # Whole-model replay through the step policy
                            # (replay + lm_head), the dispatch the retired
                            # model.forward patch used to hide inside the
                            # model.
                            step_logits = _decode_step_graph.replay_whole_model_step(
                                new_tokens
                            )
                        else:
                            step_logits = self._glm5_decode_model_forward(
                                new_tokens
                            ).logits
                    finally:
                        # The retired hook's finally: the step disarms however
                        # the forward exits.
                        if _decode_step_graph is not None:
                            _decode_step_graph.end_decode_step()
                    new_tokens_out = self._select_tokens(step_logits[:, -1, :], batch_sequences)
                    self._weight_passes.end()
                self._nsys_decode_profile_end_forward(_nsys_forward_idx)

            new_tokens = new_tokens_out
            _split_t1 = time.perf_counter()
            # End marker, queued on the same stream ahead of the token copy below.
            _fwd_ring.end(_fwd_slot, torch.cuda.current_stream(self.torch_device), tag=_probe_tag)

            if _deferred_readback:
                # [DEFERRED_READBACK] This step is enqueued; only now wait for
                # the PREVIOUS step's tokens, so its host tail (KV drain,
                # bookkeeping, next setup) runs while this forward runs.
                bs = new_tokens.shape[0]
                _rb_slot = _readback_ring.launch(
                    new_tokens, bs, torch.cuda.current_stream(self.torch_device)
                )
                _split_t2 = time.perf_counter()
                _rb_marks = []
                if _pending_step is not None:
                    _finish = self._finish_deferred_decode_step(
                        _pending_step, _readback_ring, overlapped=True, marks=_rb_marks
                    )
                    _pending_step = None
                    if _finish != _DECODE_WAIT_COMPLETED:
                        self._cohort_shutdown_observed = True
                        self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                        return decode_uuids, batch
                else:
                    _rb_marks = [_split_t2, _split_t2, _split_t2]
                # One step's host-KV appends in flight at a time: the previous
                # step's were drained just above.
                self._flush_deferred_kv_to_host()
                _split_kv = time.perf_counter()
                _pending_step = self._begin_deferred_decode_step(
                    batch, batch_sequences, _rb_slot, bs, local_iteration
                )
                _split_end = time.perf_counter()
                self._cumulative_forward_ms += (_split_end - forward_start) * 1000
                accumulate_decode_step_split(
                    _step_split,
                    deferred_decode_step_marks(
                        forward_start, _split_t0, _split_t1, _split_t2,
                        _rb_marks[0], _rb_marks[1], _rb_marks[2],
                        _split_kv, _split_end,
                    ),
                )
                _harvested = _fwd_ring.harvest()
                if _probe is not None:
                    for _tag, _elapsed_ms in _harvested:
                        _probe.record(_tag, _elapsed_ms)
                from batchgen.timing import get_decode_timer
                _dt = get_decode_timer()
                if _dt and _dt.enabled:
                    _dt.log_summary()
                    _dt.reset()
                continue

            # P1: Non-blocking GPU→CPU token transfer via pinned memory. Record the
            # exact token-readback boundary before launching host-KV copies on their
            # independent D2H stream.
            bs = new_tokens.shape[0]
            if bs > _new_tokens_pinned.shape[0]:
                _new_tokens_pinned = torch.empty(bs, 1, dtype=torch.long, pin_memory=True)
            _new_tokens_pinned[:bs].copy_(new_tokens[:bs], non_blocking=True)
            _new_tokens_ready.record(torch.cuda.current_stream(self.torch_device))

            # Host-KV offload orders its own stream with a device-side event, so
            # launching it needs no host wait. The host first waits for the
            # sampled-token readback (needed for exact EOS and output bookkeeping),
            # then drains the append tasks below.
            self._flush_deferred_kv_to_host()
            _split_t2 = time.perf_counter()
            # --- The measured production wedge point, made pollable ---
            # This was a blocking `_new_tokens_ready.synchronize()`.  A rank
            # whose peer died mid-decode blocks there below Python and runs
            # nothing again: the teardown boundary below is unreachable, and
            # aborting the dead communicator does not free it.
            # _wait_decode_tokens keeps
            # that exact call, byte for byte, whenever the shutdown probe is
            # unarmed, and otherwise polls the event so the flag can be seen.
            _decode_wait = self._wait_decode_tokens(_new_tokens_ready)
            _split_t3 = time.perf_counter()

            # --- Decode-step teardown boundary (the abandoned token wait) ---
            # The wait gave up on an event that may never fire, so NOTHING this
            # step produced may be read: the sampled tokens are not in the
            # pinned buffer, and the step's host-KV appends are parked behind
            # the same dead device work.  That is why this exit sits BEFORE the
            # per-step drain below rather than after it -- that drain is
            # unbounded and ends in a device sync, i.e. the same unwakeable
            # state one level down.  The D1 invariant it exists for is kept
            # instead by _quiesce_decode_for_cohort_shutdown, which runs the
            # same local drain under a deadline and self-exits rather than
            # unwind with those unlocked page-table readers still live.
            #
            # As with the two flag checks, the exit RETURNS (a break would run
            # the post-loop drain, which syncs errors across ranks on the
            # aborted communicator) and latches, so the supervisor names this
            # ordered-via-decode-boundary.
            if _decode_wait == _DECODE_WAIT_ABANDONED:
                self._cohort_shutdown_observed = True
                self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                return decode_uuids, batch

            # [KV_APPEND_DRAIN] Complete this step's host appends before the
            # next step. Each task is a std::async thread that reads the worker
            # view's page table on its own thread at execution time, with no
            # lock. Letting up to 256 of them stay in flight across steps meant
            # they could overlap the next admission wave's register/allocate on
            # the main thread; a torn read then lands one token's KV in a page
            # that now belongs to a freshly prefilled sequence. Measured on the
            # 512x4096 K3 contract: every victim was in a wave after the first
            # and collapsed at its 2nd or ~28th token, while the first wave (no
            # page-table mutation in flight) was clean. The drain sits after the
            # token readback only so its wait (which ends in a full device sync)
            # gets its own split slot instead of being charged to the copy
            # launch; nothing between the launch above and here touches a page
            # table. defer_errors=True keeps it a purely local wait (a guarded
            # collective would deadlock when only some ranks have tasks); the
            # deferred errors surface at the next boundary PHASE 0 or loop-exit
            # drain, both of which sync errors across ranks.
            if self._pending_kv_append_tasks:
                self._wait_pending_kv_append_tasks(defer_errors=True)

            # --- Decode-step teardown boundary (the measured wedge point) ---
            # The sync a few lines up is where a rank whose peer died mid-decode
            # is stuck, far below Python, and where the cohort abort releases it.
            # The release is SILENT: the sync returns normally and nothing raises
            # afterwards -- in graph mode nothing ever will -- so this flag test
            # is the only thing that can retire the freed rank.  It sits as close
            # to the sync as the step's own invariants allow, because the window
            # is finite: the rank resumes stepping and then re-wedges
            # permanently, with no second warning.
            #
            # It sits AFTER the drain above, not before it, and that ordering is
            # a correctness requirement rather than a preference.  The appends
            # this step launched are std::async threads holding unlocked
            # pointers into the worker view's page table, and the ordered
            # teardown this exit leads to releases that mapping.  Returning with
            # them still in flight is a use-after-free during teardown, so the
            # step always finishes draining what it started.
            #
            # The exit is a RETURN, not a break.  Breaking would fall into this
            # loop's post-loop cleanup, which drains with
            # sync_distributed_errors=True and so issues a fresh
            # dist.all_gather_object on the communicator that was just aborted
            # -- which the dead peer will never join.
            if self._cohort_shutdown_requested():
                self._cohort_shutdown_observed = True
                self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                return decode_uuids, batch

            _split_t4 = time.perf_counter()
            # One host read of this step's sampled tokens for the whole
            # microbatch, replacing two `.item()` calls per row below.
            new_token_ids = _new_tokens_pinned[:bs].reshape(-1).tolist()
            if len(new_token_ids) < len(batch_sequences):
                raise RuntimeError(
                    f"decode sampled {len(new_token_ids)} tokens for "
                    f"{len(batch_sequences)} rows"
                )

            # [COMPLETED_ROW_SKIP] A row that is already retired must not
            # receive a trajectory token and must not be advanced below;
            # losing this skip writes a token into a retired row's book.
            # The predicate is still evaluated exactly once per row, and it
            # reads only that row's own fields, so deciding every row before
            # the appends cannot change any row's answer.
            _row_active = [
                not self._is_sequence_completed(seq) for seq in batch_sequences
            ]
            # One batched QueryBook append for the step, over the live rows
            # only, instead of one pybind call per row.
            self._append_trajectory_tokens(
                [seq for seq, live in zip(batch_sequences, _row_active) if live],
                [tok for tok, live in zip(new_token_ids, _row_active) if live],
            )

            # Update sequences (reuse batch_sequences from forward pass setup)
            for i, (local_idx, seq) in enumerate(zip(batch, batch_sequences)):
                if not _row_active[i]:
                    continue

                seq.advance_one_token()

                # Already on the host from this step's single tolist()
                token_id = new_token_ids[i]
                self._apply_decode_row_token(seq, token_id, i, local_iteration)

            _split_t5 = time.perf_counter()
            self._cumulative_forward_ms += (_split_t5 - forward_start) * 1000
            # Per-step CPU wall split (setup, fwd_launch, kv_launch, readback,
            # kv_drain, bookkeeping), without adding any device sync of its own.
            accumulate_decode_step_split(
                _step_split,
                (forward_start, _split_t0, _split_t1, _split_t2, _split_t3, _split_t4, _split_t5),
            )
            # Non-blocking harvest of finished forward timing pairs; elapsed
            # time is read only from pairs whose two events already completed.
            _harvested = _fwd_ring.harvest()
            if _probe is not None:
                for _tag, _elapsed_ms in _harvested:
                    _probe.record(_tag, _elapsed_ms)

            # Decode timing ablation (BATCHGEN_DECODE_TIMING=1)
            from batchgen.timing import get_decode_timer
            _dt = get_decode_timer()
            if _dt and _dt.enabled:
                _dt.log_summary()
                _dt.reset()

        finish_decode_round(
            rank=self.rank,
            pending_step=_pending_step,
            wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
            pending_async_task=pending_async_task,
            torch_device=self.torch_device,
            step_counters=_step_counters,
            step_counters_interval_s=STEP_COUNTERS_INTERVAL_S,
            step_split=_step_split,
            fwd_ring=_fwd_ring,
            profile_capture=profile_capture,
            probe=_probe,
            teardown_decode_model_state=binder._teardown_decode_model_state,
            cumulative_decode_boundaries=self._cumulative_decode_boundaries,
            cumulative_decode_iterations=self._cumulative_decode_iterations,
            cumulative_forward_ms=self._cumulative_forward_ms,
            cumulative_boundary_ms=self._cumulative_boundary_ms,
            cb_debug=BATCHGEN_CB_DEBUG,
            decision_interval=self.DECISION_INTERVAL,
            disable_decode_watchdog=self.disable_decode_watchdog,
        )
        return decode_uuids, batch

