"""Decoupled GPU decode loop behind a model-state binder."""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Protocol

import torch
import torch.distributed as dist

from batchgen import lifespan
from batchgen.config.decode_strategy import DecodeStrategy
from batchgen.config.legacy_kv_accounting import legacy_past_kv_byte_size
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


@dataclass(frozen=True, slots=True)
class DecodeStepForwardOutcome:
    new_tokens: Any
    probe_tag: Any


def execute_decode_step_forward_and_sample(
    *,
    rank: int,
    batch: List[int],
    batch_sequences: list,
    new_tokens: Any,
    max_bs: int,
    all_rank_counts: Any,
    local_iteration: int,
    nsys_forward_idx: Any,
    torch_device: Any,
    gpu_manager: Any,
    graph_state: Any,
    core_engine: Any,
    model: Any,
    weight_passes: Any,
    decode_step_graph: Any,
    sampling_residency: Any,
    probe: Any,
    whole_graph_eager_servable_reasons: Any,
    assert_decode_step_within_graph_buckets: Callable[[int], None],
    read_decode_max_seqlen: Callable[[], int],
    read_decode_cache_seqlens: Callable[[], Any],
    read_decode_position_ids: Callable[[], Any],
    read_decode_cur_batch: Callable[[], Any],
    read_decode_attention_mask: Callable[[], Any],
    read_decode_kv_append_callbacks: Callable[[], tuple[Any, Any]],
    whole_graph_capture_signature: Callable[[int], Any],
    whole_graph_requested_for_current_batch: Callable[[], bool],
    whole_graph_path_state: Callable[[int], tuple[Any, Any, Any]],
    warn_decode_graph_span_exceeded: Callable[[int, int], None],
    whole_graph_compare_requested_for_current_batch: Callable[[], bool],
    whole_graph_timing_requested_for_current_batch: Callable[[], bool],
    decode_whole_model_segment_name: Callable[[], str],
    prepare_layer_graph_inputs: Callable[..., dict],
    whole_model_replay_page_inputs: Callable[..., tuple[Any, Any]],
    force_segmented_graph_eager: Callable[[], Any],
    compare_whole_model_graph_logits: Callable[..., dict],
    whole_graph_compare_fail_on_mismatch: Callable[[], bool],
    select_tokens: Callable[..., Any],
    decode_model_forward: Callable[[Any], Any],
    nsys_decode_profile_end_forward: Callable[[Any], None],
) -> DecodeStepForwardOutcome:
    """Execute one decode forward (CUDA graph replay or eager), sampling, and KV staging."""
    probe_tag = None
    assert_decode_step_within_graph_buckets(max_bs)
    whole_graph_active = bool(
        graph_state.glm5_whole_model_graph
        and graph_state.cuda_graph_manager is not None
    )
    if whole_graph_active:
        whole_bucket = graph_state.whole_model_bucketing.get_padded_size(max_bs)
        all_short_exceeded = bool(
            graph_state.glm5_whole_model_all_short
            and int(graph_state.glm5_whole_model_index_topk or 0)
            and read_decode_max_seqlen()
            > int(graph_state.glm5_whole_model_index_topk)
        )
        whole_graph_active = (
            not all_short_exceeded
            and whole_bucket not in graph_state.glm5_whole_model_graph_failed_buckets
            and graph_state.cuda_graph_manager.has_bucket_for_all_segments(max_bs)
            and read_decode_max_seqlen()
            <= int(getattr(graph_state.whole_model_segment, "max_seqlen", 0))
            and whole_graph_capture_signature(whole_bucket)
            == graph_state.glm5_whole_model_graph_signature
        )
    if (
        whole_graph_requested_for_current_batch()
        and not whole_graph_active
    ):
        _, required_bucket, required_reason = whole_graph_path_state(max_bs)
        if required_reason in whole_graph_eager_servable_reasons:
            warn_decode_graph_span_exceeded(
                read_decode_max_seqlen(),
                int(getattr(graph_state.whole_model_segment, "max_seqlen", 0) or 0),
            )
        else:
            raise RuntimeError(
                "GLM-5 whole-model CUDA graph was required but no replayable "
                "whole-model graph is available for this decode step "
                f"(bucket={required_bucket}, reason={required_reason})"
            )
    use_graph = (
        graph_state.whole_model_graph
        and graph_state.cuda_graph_manager is not None
        and (
            not graph_state.glm5_whole_model_graph
            or whole_graph_active
        )
    )
    if use_graph:
        whole_compare = bool(
            graph_state.glm5_whole_model_graph
            and whole_graph_compare_requested_for_current_batch()
        )
        whole_timing = bool(
            graph_state.glm5_whole_model_graph
            and whole_graph_timing_requested_for_current_batch()
        )
        whole_timing_items = {}
        skip_graph_kv_offload = False
        batch_size = len(batch)
        bucket = graph_state.whole_model_bucketing.get_padded_size(max_bs)
        k25_whole_active = graph_state.k25_whole_model_graph
        adapter_dual_active = (
            graph_state.cuda_graph_adapter is not None
            and (
                k25_whole_active
                or graph_state.glm5_whole_model_graph
            )
        )
        wm_seg_name = decode_whole_model_segment_name()
        adapter_decision = None
        adapter_batch_state = None
        if adapter_dual_active:
            adapter_batch_state = graph_state.make_batch_state(
                local_bsz=batch_size,
                max_rank_bsz=max_bs,
                rank_token_counts=all_rank_counts,
                cache_seqlens=read_decode_cache_seqlens(),
                position_ids=read_decode_position_ids(),
                max_seqlen=read_decode_max_seqlen(),
                cur_batch_sequence_ids=read_decode_cur_batch(),
                gpu_kv_manager=gpu_manager,
                decode_iter=0,
                input_ids=new_tokens,
                device=torch_device,
            )
            adapter_decision = graph_state.cuda_graph_adapter.eligibility(adapter_batch_state)
            if adapter_decision.mode.value != "whole_model":
                logging.info(
                    "Phase B: adapter eligibility=%s/%s; using legacy path for parity",
                    adapter_decision.mode.value, adapter_decision.reason,
                )
                adapter_dual_active = False
        if adapter_dual_active:
            replay_inputs = graph_state.cuda_graph_adapter.prepare_replay_inputs(
                decision=adapter_decision,
                batch_state=adapter_batch_state,
                segment_name=wm_seg_name,
            )
            if probe is not None:
                probe_tag = probe.before_replay(local_iteration)
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                replay_start = time.perf_counter()
            graph_out = graph_state.cuda_graph_manager.replay(
                wm_seg_name, max_bs, **replay_inputs,
            )
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                whole_timing_items["replay_ms"] = (
                    time.perf_counter() - replay_start
                ) * 1000.0
            if k25_whole_active:
                dbg = graph_state.cuda_graph_adapter.debug_options(adapter_batch_state)
                if dbg.compare_against_eager:
                    graph_cmp = {}
                    for k, v in graph_out.items():
                        vs = v[:batch_size]
                        if k.startswith("probe_layer_") and k.endswith("_hidden"):
                            idx = int(k[len("probe_layer_"):-len("_hidden")])
                            graph_cmp[f"hidden_states_layer_{idx}"] = vs
                        else:
                            graph_cmp[k] = vs
                    report = graph_state.compare_decode_outputs(
                        adapter=graph_state.cuda_graph_adapter,
                        decision=adapter_decision,
                        batch_state=adapter_batch_state,
                        segment_name=wm_seg_name,
                        captured_inputs=replay_inputs,
                        graph_outputs=graph_cmp,
                        probe_layers=dbg.probe_layers,
                        atol=dbg.compare_atol,
                        rtol=dbg.compare_rtol,
                        fail_on_mismatch=dbg.fail_on_mismatch,
                    )
                    log_fn = logging.info if report.passed else logging.error
                    log_fn(
                        "[K25_WHOLE_GRAPH_COMPARE] rank=%s bucket=%s batch=%s "
                        "status=%s max_abs=%.6g max_rel=%.6g mismatched=%s "
                        "probes=%s",
                        rank, adapter_decision.bucket, batch_size,
                        "OK" if report.passed else "MISMATCH",
                        report.max_abs, report.max_rel,
                        report.mismatched_keys, report.probe_results,
                    )
        elif graph_state.glm5_whole_model_graph:
            aux_manager = getattr(
                gpu_manager,
                "auxiliary",
                getattr(core_engine, "gpu_paged_kv_manager_aux", None),
            )
            if aux_manager is None:
                raise RuntimeError("GLM-5 whole-model graph replay requires auxiliary GPU KV manager")
            graph_inputs = prepare_layer_graph_inputs(
                local_bsz=batch_size,
                bucket=bucket,
                gpu_manager=gpu_manager,
                graph_max_seqlen_override=int(getattr(graph_state.whole_model_segment, "max_seqlen", 0) or 0),
            )
            if probe is not None:
                probe_tag = probe.before_replay(local_iteration)
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                replay_start = time.perf_counter()
            graph_out = graph_state.cuda_graph_manager.replay(
                "glm5_whole_model", max_bs,
                input_ids=new_tokens[:batch_size],
                cache_seqlens=graph_inputs["cache_seqlens"],
                position_ids=graph_inputs["position_ids"],
                primary_slot_indices=graph_inputs["primary_slot_indices"],
                aux_slot_indices=graph_inputs["aux_slot_indices"],
                rank_token_counts=all_rank_counts,
                num_valid_tokens=graph_inputs["num_valid_tokens"],
            )
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                whole_timing_items["replay_ms"] = (
                    time.perf_counter() - replay_start
                ) * 1000.0
        else:
            pt_mgr = gpu_manager._gpu_page_table_manager
            pt_slice, slot_slice = whole_model_replay_page_inputs(
                active_page_table=pt_mgr.gpu_table,
                slot_index_tensor=pt_mgr._slot_index_tensor,
                batch_size=batch_size,
                max_pages_per_seq=graph_state.whole_model_segment.max_pages_per_seq,
                device=torch_device,
            )
            graph_out = graph_state.cuda_graph_manager.replay(
                "whole_model", bucket,
                input_ids=new_tokens,
                cache_seqlens=read_decode_cache_seqlens()[:batch_size],
                page_table=pt_slice,
                slot_indices=slot_slice,
            )

        logits = graph_out["logits"][:batch_size]
        graph_hidden_states = graph_out.get("hidden_states")
        if graph_hidden_states is not None:
            graph_hidden_states = graph_hidden_states[:batch_size]
        if whole_compare:
            graph_probe_hidden_states = {
                key: value[:batch_size]
                for key, value in graph_out.items()
                if key.startswith("probe_layer_")
            }
            graph_tokens_for_compare = greedy_decode(logits)
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                eager_start = time.perf_counter()
            with force_segmented_graph_eager():
                if getattr(graph_state.whole_model_segment, "compare_probe_layers", ()):
                    eager_probe_outputs = graph_state.whole_model_segment.run_model_with_probes(
                        input_ids=new_tokens,
                        attention_mask=read_decode_attention_mask(),
                        position_ids=read_decode_position_ids(),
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
                    eager_model_outputs = model.model(
                        input_ids=new_tokens,
                        attention_mask=read_decode_attention_mask(),
                        position_ids=read_decode_position_ids(),
                        use_cache=False,
                    )
                    eager_hidden_states = eager_model_outputs[0][:, -1, :]
                    eager_logits = model.lm_head(eager_model_outputs[0])[:, -1, :]
                    eager_probe_hidden_states = {}
            if whole_timing:
                torch.cuda.synchronize(torch_device)
                whole_timing_items["eager_ms"] = (
                    time.perf_counter() - eager_start
                ) * 1000.0
            eager_tokens_for_compare = greedy_decode(eager_logits)
            new_tokens_out = select_tokens(eager_logits, batch_sequences)
            compare = compare_whole_model_graph_logits(
                eager_logits=eager_logits,
                graph_logits=logits,
                eager_hidden_states=eager_hidden_states,
                graph_hidden_states=graph_hidden_states,
                eager_probe_hidden_states=eager_probe_hidden_states,
                graph_probe_hidden_states=graph_probe_hidden_states,
                eager_tokens=eager_tokens_for_compare,
                graph_tokens=graph_tokens_for_compare,
            )
            log_fn = logging.info if compare["ok"] else logging.error
            log_fn(
                "[GLM5_WHOLE_GRAPH_COMPARE] rank=%s bucket=%s batch=%s status=%s "
                "max_abs=%.6g mean_abs=%.6g hidden_max_abs=%.6g "
                "hidden_mean_abs=%.6g probe_first_mismatch=%s "
                "probe_max_abs=%.6g probe_mean_abs=%.6g "
                "argmax_mismatch=%s token_mismatch=%s",
                rank,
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
            if not compare["ok"] and whole_graph_compare_fail_on_mismatch():
                raise RuntimeError(f"GLM-5 whole-model CUDA graph compare mismatch: {compare}")
            skip_graph_kv_offload = True
        else:
            new_tokens_out = select_tokens(
                logits,
                batch_sequences,
                residency=sampling_residency,
                batch_rows=batch,
            )

        if not skip_graph_kv_offload and adapter_dual_active:
            if whole_timing:
                offload_start = time.perf_counter()
            graph_state.cuda_graph_adapter.stage_post_graph_kv(
                decision=adapter_decision,
                batch_state=adapter_batch_state,
                graph_outputs=graph_out,
            )
            if whole_timing:
                whole_timing_items["offload_callback_ms"] = (
                    time.perf_counter() - offload_start
                ) * 1000.0
        elif not skip_graph_kv_offload:
            if whole_timing:
                offload_start = time.perf_counter()
            kv_cb, aux_cb = read_decode_kv_append_callbacks()
            wm_seg = graph_state.whole_model_segment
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
                    v_buf = kv_buf.get("value")
                    v_clone = (
                        v_buf[:batch_size].clone()
                        if v_buf is not None
                        and v_buf.numel() > 0
                        and not getattr(wm_seg, "_no_v_cache", False)
                        else None
                    )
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
            if whole_timing:
                whole_timing_items["offload_callback_ms"] = (
                    time.perf_counter() - offload_start
                ) * 1000.0
        if whole_timing:
            logging.info(
                "[GLM5_WHOLE_GRAPH_TIMING] rank=%s bucket=%s batch=%s replay_ms=%.3f "
                "eager_ms=%.3f offload_callback_ms=%.3f compare=%s",
                rank,
                bucket,
                batch_size,
                whole_timing_items.get("replay_ms", -1.0),
                whole_timing_items.get("eager_ms", -1.0),
                whole_timing_items.get("offload_callback_ms", -1.0),
                whole_compare,
            )
    else:
        weight_passes.begin(carry=True)
        wm_step_armed = (
            decode_step_graph is not None
            and decode_step_graph.begin_decode_step(new_tokens)
        )
        try:
            if wm_step_armed:
                step_logits = decode_step_graph.replay_whole_model_step(
                    new_tokens
                )
            else:
                step_logits = decode_model_forward(
                    new_tokens
                ).logits
        finally:
            if decode_step_graph is not None:
                decode_step_graph.end_decode_step()
        new_tokens_out = select_tokens(step_logits[:, -1, :], batch_sequences)
        weight_passes.end()
    nsys_decode_profile_end_forward(nsys_forward_idx)
    return DecodeStepForwardOutcome(
        new_tokens=new_tokens_out,
        probe_tag=probe_tag,
    )


_READBACK_SHUTDOWN = "shutdown"
_READBACK_COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class DecodeStepReadbackOutcome:
    control: str
    pending_step: Any
    new_tokens_pinned: Any
    forward_ms_delta: float


def complete_decode_step_readback(
    *,
    deferred_readback: bool,
    new_tokens: Any,
    batch: List[int],
    batch_sequences: list,
    local_iteration: int,
    forward_start: float,
    split_t0: float,
    split_t1: float,
    torch_device: Any,
    readback_ring: Any,
    pending_step: Any,
    new_tokens_pinned: Any,
    new_tokens_ready: Any,
    pending_kv_append_tasks: list,
    step_split: Any,
    fwd_ring: Any,
    probe: Any,
    finish_deferred_decode_step: Callable[..., Any],
    begin_deferred_decode_step: Callable[..., Any],
    flush_deferred_kv_to_host: Callable[[], None],
    wait_decode_tokens: Callable[[Any], Any],
    wait_pending_kv_append_tasks: Callable[..., Any],
    cohort_shutdown_requested: Callable[[], bool],
    is_sequence_completed: Callable[[Any], bool],
    append_trajectory_tokens: Callable[[list, list], None],
    apply_decode_row_token: Callable[[Any, int, int, int], None],
) -> DecodeStepReadbackOutcome:
    """Complete deferred or immediate token readback, host KV drain, writeback, and timing."""
    if deferred_readback:
        bs = new_tokens.shape[0]
        rb_slot = readback_ring.launch(
            new_tokens, bs, torch.cuda.current_stream(torch_device)
        )
        split_t2 = time.perf_counter()
        rb_marks = []
        if pending_step is not None:
            finish = finish_deferred_decode_step(
                pending_step, readback_ring, overlapped=True, marks=rb_marks
            )
            pending_step = None
            if finish != _DECODE_WAIT_COMPLETED:
                return DecodeStepReadbackOutcome(
                    control=_READBACK_SHUTDOWN,
                    pending_step=pending_step,
                    new_tokens_pinned=new_tokens_pinned,
                    forward_ms_delta=0.0,
                )
        else:
            rb_marks = [split_t2, split_t2, split_t2]
        flush_deferred_kv_to_host()
        split_kv = time.perf_counter()
        pending_step = begin_deferred_decode_step(
            batch, batch_sequences, rb_slot, bs, local_iteration
        )
        split_end = time.perf_counter()
        forward_ms_delta = (split_end - forward_start) * 1000
        accumulate_decode_step_split(
            step_split,
            deferred_decode_step_marks(
                forward_start, split_t0, split_t1, split_t2,
                rb_marks[0], rb_marks[1], rb_marks[2],
                split_kv, split_end,
            ),
        )
        harvested = fwd_ring.harvest()
        if probe is not None:
            for tag, elapsed_ms in harvested:
                probe.record(tag, elapsed_ms)
        from batchgen.timing import get_decode_timer
        dt = get_decode_timer()
        if dt and dt.enabled:
            dt.log_summary()
            dt.reset()
        return DecodeStepReadbackOutcome(
            control=_READBACK_COMPLETED,
            pending_step=pending_step,
            new_tokens_pinned=new_tokens_pinned,
            forward_ms_delta=forward_ms_delta,
        )

    bs = new_tokens.shape[0]
    if bs > new_tokens_pinned.shape[0]:
        new_tokens_pinned = torch.empty(bs, 1, dtype=torch.long, pin_memory=True)
    new_tokens_pinned[:bs].copy_(new_tokens[:bs], non_blocking=True)
    new_tokens_ready.record(torch.cuda.current_stream(torch_device))

    flush_deferred_kv_to_host()
    split_t2 = time.perf_counter()
    decode_wait = wait_decode_tokens(new_tokens_ready)
    split_t3 = time.perf_counter()

    if decode_wait == _DECODE_WAIT_ABANDONED:
        return DecodeStepReadbackOutcome(
            control=_READBACK_SHUTDOWN,
            pending_step=pending_step,
            new_tokens_pinned=new_tokens_pinned,
            forward_ms_delta=0.0,
        )

    if pending_kv_append_tasks:
        wait_pending_kv_append_tasks(defer_errors=True)

    if cohort_shutdown_requested():
        return DecodeStepReadbackOutcome(
            control=_READBACK_SHUTDOWN,
            pending_step=pending_step,
            new_tokens_pinned=new_tokens_pinned,
            forward_ms_delta=0.0,
        )

    split_t4 = time.perf_counter()
    new_token_ids = new_tokens_pinned[:bs].reshape(-1).tolist()
    if len(new_token_ids) < len(batch_sequences):
        raise RuntimeError(
            f"decode sampled {len(new_token_ids)} tokens for "
            f"{len(batch_sequences)} rows"
        )

    row_active = [
        not is_sequence_completed(seq) for seq in batch_sequences
    ]
    append_trajectory_tokens(
        [seq for seq, live in zip(batch_sequences, row_active) if live],
        [tok for tok, live in zip(new_token_ids, row_active) if live],
    )

    for i, (_local_idx, seq) in enumerate(zip(batch, batch_sequences)):
        if not row_active[i]:
            continue
        seq.advance_one_token()
        token_id = new_token_ids[i]
        apply_decode_row_token(seq, token_id, i, local_iteration)

    split_t5 = time.perf_counter()
    forward_ms_delta = (split_t5 - forward_start) * 1000
    accumulate_decode_step_split(
        step_split,
        (forward_start, split_t0, split_t1, split_t2, split_t3, split_t4, split_t5),
    )
    harvested = fwd_ring.harvest()
    if probe is not None:
        for tag, elapsed_ms in harvested:
            probe.record(tag, elapsed_ms)

    from batchgen.timing import get_decode_timer
    dt = get_decode_timer()
    if dt and dt.enabled:
        dt.log_summary()
        dt.reset()
    return DecodeStepReadbackOutcome(
        control=_READBACK_COMPLETED,
        pending_step=pending_step,
        new_tokens_pinned=new_tokens_pinned,
        forward_ms_delta=forward_ms_delta,
    )


def prepare_decode_wave_model_and_kv(
    *,
    rank: int,
    local_rank: int,
    comm: Any,
    max_decode_rank_bsz: Callable[[], int],
    load_decode_model: Callable[[Any], None],
    init_gpu_kv_with_actual_size: Callable[[], None],
) -> None:
    """Slot 13: load decode model, log HBM footprint, and initialize GPU KV pool."""
    logging.info(
        f"[DECODE] Rank {rank}: entering decode configure "
        f"(decode_width={max_decode_rank_bsz()})"
    )
    load_decode_model(comm)

    if torch.cuda.is_available():
        free_mem, _total_mem = torch.cuda.mem_get_info(local_rank)
        allocated = torch.cuda.memory_allocated(local_rank) / 1e9
        logging.info(
            f"[HBM] Rank {rank} AFTER decode model: "
            f"free={free_mem/1e9:.2f}GB alloc={allocated:.2f}GB"
        )

    init_gpu_kv_with_actual_size()


def select_and_sync_decode_wave_batch(
    *,
    rank: int,
    global_batch: Any,
    uuid_to_local_map: Mapping[str, int],
    sequences_with_gpu_kv: GpuResidencySet,
    prepare_decode_batch: Callable[[], List[str]],
    sync_decode_uuids_tensor: Callable[[List[str]], List[str]],
    sync_completion_status_tensor: Callable[[List[str]], tuple[set[str], List[str]]],
    sync_sequence_metadata: Callable[[List[str]], None],
    gather_completed_tokens: Callable[[List[str]], Mapping[str, Any]],
    get_local_indices_for_uuids: Callable[[List[str]], List[int]],
    release_gpu_kv_pages: Callable[[List[int]], None],
    release_host_kv_pages_for_batch: Callable[..., None],
    report_completion: Callable[..., None],
) -> List[str]:
    """Slot 14: select decode candidates, sync completions, release KV, and deliver."""
    decode_uuids = prepare_decode_batch()

    current_decoding = global_batch.get_sequences_by_status(SequenceStatus.IN_DECODE)
    seen = set(decode_uuids)
    for uuid in current_decoding:
        if uuid not in seen:
            decode_uuids.append(uuid)
            seen.add(uuid)

    decode_uuids.sort(key=lambda u: global_batch.get_sequence(u).global_idx)
    decode_uuids = sync_decode_uuids_tensor(decode_uuids)
    global_completed, decode_uuids = sync_completion_status_tensor(decode_uuids)

    if global_completed:
        sync_sequence_metadata(list(global_completed))
        gathered_texts = gather_completed_tokens(list(global_completed))
        completed_list = list(global_completed)
        my_completed = [u for u in completed_list if u in uuid_to_local_map]
        if my_completed:
            gpu_allocated = [u for u in my_completed if u in sequences_with_gpu_kv]
            if gpu_allocated:
                release_gpu_kv_pages(get_local_indices_for_uuids(gpu_allocated))
            release_host_kv_pages_for_batch(
                my_completed,
                remaining_decode_uuids=[
                    u for u in current_decoding
                    if u not in global_completed
                ],
            )
        for uuid in completed_list:
            seq = global_batch.get_sequence(uuid)
            if seq is not None:
                seq.finish_and_release()
                sequences_with_gpu_kv.drop(uuid)
        for uuid in completed_list:
            seq = global_batch.get_sequence(uuid)
            if seq is not None and seq.status == SequenceStatus.COMPLETED:
                report_completion(uuid, gathered_text=gathered_texts.get(uuid))
            elif seq is not None:
                logging.warning(
                    f"Rank {rank}: Skipping _report_completion for {uuid[:8]} "
                    f"(status={seq.status.name}, expected COMPLETED). "
                    "Likely stale eos_reached from pre-eviction cycle."
                )

    if not decode_uuids:
        return []

    for uuid in decode_uuids:
        seq = global_batch.get_sequence(uuid)
        prev_status = "ON_HOLD" if seq.had_initial_gpu_reservation else "PREFILLED"
        seq.log_event(SeqEvent.DECODE_START, rank, f"from={prev_status}")

    return decode_uuids


@dataclass(frozen=True, slots=True)
class DecodeWaveConfigOutcome:
    local_decode_indices: List[int]
    config_elapsed_s: float


def configure_decode_wave_local_rows_and_graphs(
    *,
    rank: int,
    decode_uuids: List[str],
    global_batch: Any,
    decode_entry_edge: Any,
    attn_wrapper_base: Any,
    bind_phase_debug: Callable[..., None],
    sync_sequence_metadata: Callable[[List[str]], None],
    assign_decode_dp_groups: Callable[[List[str]], None],
    check_local_binding_matches_group: Callable[[List[str], str], None],
    restore_kda_states_for_decode: Callable[[List[str]], None],
    get_local_indices_for_uuids: Callable[[List[str]], List[int]],
    debug_sequences_for_decode_uuids: Callable[[List[str]], list],
    adopt_debug_state: Callable[[str], None],
    debug_values: Callable[[], Any],
    configure_dispatch_trace: Callable[[list], None],
    config_decoding_for_batch: Callable[[List[str], List[int]], None],
    sync_decode_moe_rank_counts: Callable[..., Any],
    bind_decode_attention_metadata_for_graph_config: Callable[[List[int]], None],
    update_batch_status: Callable[[List[str], Any, Any], None],
    prewarm_decode_jit: Callable[[], None],
    configure_criticality_probe: Callable[[Any], None],
    decode_graph_capture_needed_at_configure: Callable[[bool], bool],
    warmup_cuda_graphs: Callable[[], None],
) -> DecodeWaveConfigOutcome:
    """Slot 15: bind local decode rows, configure decode metadata, and warm graphs."""
    if decode_uuids:
        sync_sequence_metadata(decode_uuids)

    assign_decode_dp_groups(decode_uuids)
    check_local_binding_matches_group(decode_uuids, "decode entry")
    restore_kda_states_for_decode(decode_uuids)
    local_decode_indices = get_local_indices_for_uuids(decode_uuids)
    global_decode_sequences = debug_sequences_for_decode_uuids(decode_uuids)
    adopt_debug_state("decode")
    bind_phase_debug(
        attn_wrapper_base,
        batchgen_debug=debug_values(),
    )
    configure_dispatch_trace(global_decode_sequences)

    config_start = time.perf_counter()
    config_decoding_for_batch(decode_uuids, local_decode_indices)
    sync_decode_moe_rank_counts(
        local_decode_indices,
        reason="pre_decode_warmup",
    )
    bind_decode_attention_metadata_for_graph_config(local_decode_indices)
    config_elapsed_s = time.perf_counter() - config_start
    update_batch_status(decode_uuids, SequenceStatus.IN_DECODE, decode_entry_edge)
    sync_sequence_metadata(decode_uuids)

    prewarm_decode_jit()
    configure_criticality_probe(debug_values())

    has_queueing = global_batch.has_queueing()
    if decode_graph_capture_needed_at_configure(has_queueing):
        if has_queueing:
            logging.info(
                f"Rank {rank}: warming decode CUDA graph with queued "
                "prefill work still pending when the requested graph path supports it"
            )
        warmup_cuda_graphs()

    return DecodeWaveConfigOutcome(
        local_decode_indices=local_decode_indices,
        config_elapsed_s=config_elapsed_s,
    )


@dataclass(frozen=True, slots=True)
class DecodeWaveExitOutcome:
    break_for_prefill: bool


def finalize_decode_wave_interval(
    *,
    rank: int,
    decode_uuids: List[str],
    decode_group_idx: int,
    global_batch: Any,
    admission_queue: Any,
    enable_host_kv_eviction: bool,
    multi_batch_diag: bool,
    finish_decode_interval: Callable[[], None],
    poll_admissions: Callable[[], Any],
    check_host_kv_watermark_trigger: Callable[[], bool],
    put_sequences_on_hold: Callable[[List[str]], None],
) -> DecodeWaveExitOutcome:
    """Slot 16: finish decode interval, poll admissions, and break for prefill if triggered."""
    finish_decode_interval()
    dist.barrier()

    if admission_queue is not None:
        admitted = poll_admissions()
        if admitted and rank == 0:
            logging.info(f"[DECODE] Mid-cycle admission, total in batch: {len(global_batch)}")

    has_pending = global_batch.has_queueing() or (
        enable_host_kv_eviction and global_batch.has_evicted()
    )
    needs_prefill = has_pending and check_host_kv_watermark_trigger()
    if needs_prefill:
        if rank == 0:
            num_queued = len(global_batch.get_sequences_by_status(SequenceStatus.QUEUEING))
            num_evicted = (
                len(global_batch.get_sequences_by_status(SequenceStatus.EVICTED))
                if enable_host_kv_eviction
                else 0
            )
            logging.info(
                f"[DECODE] Breaking for prefill (watermark) - {num_queued} queued, {num_evicted} evicted"
            )
        in_decode_uuids = [
            u for u in decode_uuids
            if global_batch.get_sequence(u).status == SequenceStatus.IN_DECODE
        ]
        if multi_batch_diag and rank == 0 and in_decode_uuids:
            sample = in_decode_uuids[:5]
            for u in sample:
                s = global_batch.get_sequence(u)
                logging.info(
                    f"[MULTI_DIAG] ON_HOLD transition: {u[:8]} gid={s.global_idx} "
                    f"decoded={s.decoded_length} ctx={s.current_context_length} "
                    f"prompt={s.prompt_length} gpu_pages={s.gpu_pages_allocated}"
                )
            logging.info(
                f"[MULTI_DIAG] Putting {len(in_decode_uuids)} seqs ON_HOLD (decode_group={decode_group_idx})"
            )
        if in_decode_uuids:
            put_sequences_on_hold(in_decode_uuids)
        return DecodeWaveExitOutcome(break_for_prefill=True)

    return DecodeWaveExitOutcome(break_for_prefill=False)


@dataclass(frozen=True, slots=True)
class LegacyDecodeBoundaryOutcome:
    decode_uuids: List[str]
    batch: List[int]
    should_break: bool


def run_legacy_decode_page_boundary(
    *,
    decode_uuids: List[str],
    batch: List[int],
    new_token_idx: int,
    uuid_to_local_map: Mapping[str, int],
    sequences_with_gpu_kv: GpuResidencySet,
    completion_edge: Any,
    barrier: Callable[[], None],
    check_and_handle_completions: Callable[
        [List[str], List[int], int], tuple[List[str], List[int], List[str]]
    ],
    update_batch_status: Callable[[List[str], SequenceStatus, Any], None],
    gather_completed_tokens: Callable[[List[str]], Mapping[str, Any]],
    get_local_indices_for_uuids: Callable[[List[str]], List[int]],
    release_gpu_kv_pages: Callable[[List[int]], None],
    release_host_kv_pages_for_batch: Callable[..., None],
    report_completion: Callable[..., None],
    try_load_new_sequences: Callable[
        [List[str], List[int]], tuple[List[str], List[int]]
    ],
) -> LegacyDecodeBoundaryOutcome:
    """Slot 17: legacy decode page-boundary completion, KV release, and reload."""
    barrier()

    decode_uuids, batch, completed_uuids = check_and_handle_completions(
        decode_uuids, batch, new_token_idx
    )

    if completed_uuids:
        update_batch_status(
            completed_uuids, SequenceStatus.COMPLETED, completion_edge
        )
        gathered_texts = gather_completed_tokens(completed_uuids)
        # ORDERING FIX: release GPU/host KV BEFORE report_completion pops local_map entries.
        my_completed = [u for u in completed_uuids if u in uuid_to_local_map]
        if my_completed:
            gpu_allocated = [u for u in my_completed if u in sequences_with_gpu_kv]
            if gpu_allocated:
                release_gpu_kv_pages(get_local_indices_for_uuids(gpu_allocated))
        release_host_kv_pages_for_batch(
            completed_uuids,
            remaining_decode_uuids=decode_uuids,
        )
        for uuid in completed_uuids:
            report_completion(uuid, gathered_text=gathered_texts.get(uuid))

    if decode_uuids:
        decode_uuids, batch = try_load_new_sequences(decode_uuids, batch)

    barrier()
    return LegacyDecodeBoundaryOutcome(
        decode_uuids=decode_uuids,
        batch=batch,
        should_break=not decode_uuids,
    )


def _advance_legacy_decode_sequences(
    *,
    batch: List[int],
    token_ids: List[int],
    rank: int,
    global_batch: Any,
    local_to_uuid_map: Mapping[int, str],
    rep_detection: bool,
    should_stop_at_eos: Callable[[int, Any], bool],
    repetition_check_enabled: Callable[[Any], bool],
) -> None:
    for i, local_idx in enumerate(batch):
        uuid = local_to_uuid_map[local_idx]
        seq = global_batch.get_sequence(uuid)
        seq.advance_one_token()

        token_id = token_ids[i]
        if should_stop_at_eos(token_id, seq):
            seq.eos_reached = True

        if seq.decoded_length >= seq.max_decode_length:
            seq.eos_reached = True

        if rep_detection and not seq._rep_detected and repetition_check_enabled(seq):
            if token_id == seq._rep_last_token:
                seq._rep_count += 1
                if seq._rep_count >= 32:
                    seq._rep_detected = True
                    seq.eos_reached = True
                    seq.log_event(
                        SeqEvent.REPETITION,
                        rank,
                        f"token={token_id}, count={seq._rep_count}",
                    )
                    lifespan.dump_lifespan(
                        seq.uuid, seq.global_idx, seq._lifespan_log, "REPETITION"
                    )
            else:
                seq._rep_last_token = token_id
                seq._rep_count = 1


def run_legacy_cpu_attn_decode_step(
    *,
    new_tokens: torch.Tensor,
    batch: List[int],
    new_token_idx: int,
    rank: int,
    torch_device: Any,
    use_mask_position_ids: bool,
    model: Any,
    global_batch: Any,
    local_to_uuid_map: Mapping[int, str],
    weight_passes: Any,
    attn_wrapper_base: Any,
    rep_detection: bool,
    bind_step: Callable[..., None],
    create_position_ids_from_attention_mask: Callable[[torch.Tensor], torch.Tensor],
    select_tokens: Callable[[torch.Tensor, List[Any]], torch.Tensor],
    update_new_token: Callable[[torch.Tensor, List[int], int], List[int]],
    should_stop_at_eos: Callable[[int, Any], bool],
    repetition_check_enabled: Callable[[Any], bool],
) -> torch.Tensor:
    """Slot 18a: execute one legacy CPU_ATTN decode step."""
    with torch.inference_mode():
        bind_step(attn_wrapper_base, cur_batch=[batch])
        cache_seqlens = [
            global_batch.get_sequence(local_to_uuid_map[query_idx]).current_context_length
            for query_idx in batch
        ]
        max_len = max(cache_seqlens, default=0)
        seqlens_tensor = torch.tensor(cache_seqlens, dtype=torch.int64)
        positions = torch.arange(max_len)
        attention_mask = (positions.unsqueeze(0) < seqlens_tensor.unsqueeze(1)).to(torch.int64)
        if not use_mask_position_ids:
            position_ids = (seqlens_tensor - 1).unsqueeze(-1)
        else:
            position_ids = create_position_ids_from_attention_mask(attention_mask)

        bind_step(
            attn_wrapper_base,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        weight_passes.begin(carry=True)
        model_out = model(
            new_tokens.to(torch_device),
            attention_mask=attention_mask.to(torch_device),
            use_cache=False,
        )
        batch_sequences = [
            global_batch.get_sequence(local_to_uuid_map[local_idx])
            for local_idx in batch
        ]
        new_tokens = select_tokens(model_out.logits[:, -1, :], batch_sequences)
        weight_passes.end()
        token_ids = update_new_token(new_tokens, batch, new_token_idx)
        _advance_legacy_decode_sequences(
            batch=batch,
            token_ids=token_ids,
            rank=rank,
            global_batch=global_batch,
            local_to_uuid_map=local_to_uuid_map,
            rep_detection=rep_detection,
            should_stop_at_eos=should_stop_at_eos,
            repetition_check_enabled=repetition_check_enabled,
        )
    return new_tokens


def run_legacy_microbatch_gpu_decode_step(
    *,
    new_tokens: torch.Tensor,
    batch: List[int],
    new_token_idx: int,
    rank: int,
    torch_device: Any,
    model_config: Any,
    use_mask_position_ids: bool,
    max_input_length: int,
    attn_decoding_micro_batch_size: int,
    core_engine: Any,
    model: Any,
    global_batch: Any,
    local_to_uuid_map: Mapping[int, str],
    weight_passes: Any,
    attn_wrapper_base: Any,
    rep_detection: bool,
    bind_step: Callable[..., None],
    create_position_ids_from_attention_mask: Callable[[torch.Tensor], torch.Tensor],
    select_tokens: Callable[[torch.Tensor, List[Any]], torch.Tensor],
    update_new_token: Callable[[torch.Tensor, List[int], int], List[int]],
    should_stop_at_eos: Callable[[int, Any], bool],
    repetition_check_enabled: Callable[[Any], bool],
) -> torch.Tensor:
    """Slot 18b: execute one legacy LEGACY_MICROBATCH_GPU decode step."""
    micro_batch_size = attn_decoding_micro_batch_size
    num_micro_batches = math.ceil(len(batch) / micro_batch_size)
    micro_batches = [
        batch[micro_batch_idx * micro_batch_size : (micro_batch_idx + 1) * micro_batch_size]
        for micro_batch_idx in range(num_micro_batches)
    ]
    bind_step(attn_wrapper_base, cur_batch=micro_batches)
    cache_seqlens = [
        global_batch.get_sequence(local_to_uuid_map[query_idx]).current_context_length
        for query_idx in batch
    ]
    max_cache_len = max(cache_seqlens, default=0)

    if (new_token_idx - 1) % 32 == 0:
        for idx in range(new_token_idx - 1, new_token_idx + 31):
            past_kv_byte_size = legacy_past_kv_byte_size(
                model_config,
                max_input_length=max_input_length,
                token_idx=idx,
                max_cache_len=max_cache_len,
            )
            for layer_idx in range(model_config.num_hidden_layers):
                for micro_batch_idx in range(num_micro_batches):
                    cur_batch = micro_batches[micro_batch_idx]
                    core_engine.submit_to_KV_queue(
                        cur_batch, micro_batch_idx, layer_idx, past_kv_byte_size,
                    )

    with torch.inference_mode():
        seqlens_tensor = torch.tensor(cache_seqlens, dtype=torch.int64, device=torch_device)
        positions = torch.arange(max_cache_len, device=torch_device)
        attention_mask = (positions.unsqueeze(0) < seqlens_tensor.unsqueeze(1)).to(torch.int64)
        if use_mask_position_ids:
            position_ids = create_position_ids_from_attention_mask(attention_mask)
        else:
            position_ids = (seqlens_tensor - 1).unsqueeze(-1)

        bind_step(
            attn_wrapper_base,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        weight_passes.begin(carry=True)
        model_out = model(
            new_tokens.to(torch_device),
            attention_mask=attention_mask.to(torch_device),
            use_cache=False,
        )
        batch_sequences = [
            global_batch.get_sequence(local_to_uuid_map[local_idx])
            for local_idx in batch
        ]
        new_tokens = select_tokens(model_out.logits[:, -1, :], batch_sequences)
        weight_passes.end()
        token_ids = update_new_token(new_tokens, batch, new_token_idx)
        _advance_legacy_decode_sequences(
            batch=batch,
            token_ids=token_ids,
            rank=rank,
            global_batch=global_batch,
            local_to_uuid_map=local_to_uuid_map,
            rep_detection=rep_detection,
            should_stop_at_eos=should_stop_at_eos,
            repetition_check_enabled=repetition_check_enabled,
        )
    return new_tokens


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

                _fwd_out = execute_decode_step_forward_and_sample(
                    rank=self.rank,
                    batch=batch,
                    batch_sequences=batch_sequences,
                    new_tokens=new_tokens,
                    max_bs=_max_bs,
                    all_rank_counts=_all_rank_counts,
                    local_iteration=local_iteration,
                    nsys_forward_idx=_nsys_forward_idx,
                    torch_device=self.torch_device,
                    gpu_manager=gpu_manager,
                    graph_state=self._graph,
                    core_engine=self.core_engine,
                    model=self.model,
                    weight_passes=self._weight_passes,
                    decode_step_graph=_decode_step_graph,
                    sampling_residency=_sampling_residency,
                    probe=_probe,
                    whole_graph_eager_servable_reasons=self._WHOLE_GRAPH_EAGER_SERVABLE_REASONS,
                    assert_decode_step_within_graph_buckets=self._assert_decode_step_within_graph_buckets,
                    read_decode_max_seqlen=binder._read_decode_max_seqlen,
                    read_decode_cache_seqlens=binder._read_decode_cache_seqlens,
                    read_decode_position_ids=binder._read_decode_position_ids,
                    read_decode_cur_batch=binder._read_decode_cur_batch,
                    read_decode_attention_mask=binder._read_decode_attention_mask,
                    read_decode_kv_append_callbacks=binder._read_decode_kv_append_callbacks,
                    whole_graph_capture_signature=self._glm5_whole_model_graph_capture_signature,
                    whole_graph_requested_for_current_batch=(
                        self._glm5_whole_model_graph_requested_for_current_batch
                    ),
                    whole_graph_path_state=self._glm5_whole_graph_path_state,
                    warn_decode_graph_span_exceeded=self._warn_decode_graph_span_exceeded,
                    whole_graph_compare_requested_for_current_batch=(
                        self._glm5_whole_model_graph_compare_requested_for_current_batch
                    ),
                    whole_graph_timing_requested_for_current_batch=(
                        self._glm5_whole_model_graph_timing_requested_for_current_batch
                    ),
                    decode_whole_model_segment_name=self._decode_whole_model_segment_name,
                    prepare_layer_graph_inputs=self._prepare_glm5_layer_graph_inputs,
                    whole_model_replay_page_inputs=self._whole_model_replay_page_inputs,
                    force_segmented_graph_eager=self._glm5_force_segmented_graph_eager,
                    compare_whole_model_graph_logits=self._compare_glm5_whole_model_graph_logits,
                    whole_graph_compare_fail_on_mismatch=(
                        self._glm5_whole_model_graph_compare_fail_on_mismatch
                    ),
                    select_tokens=self._select_tokens,
                    decode_model_forward=self._glm5_decode_model_forward,
                    nsys_decode_profile_end_forward=self._nsys_decode_profile_end_forward,
                )
                new_tokens_out = _fwd_out.new_tokens
                _probe_tag = _fwd_out.probe_tag
                del _fwd_out

            new_tokens = new_tokens_out
            _split_t1 = time.perf_counter()
            # End marker, queued on the same stream ahead of the token copy below.
            _fwd_ring.end(_fwd_slot, torch.cuda.current_stream(self.torch_device), tag=_probe_tag)

            _rb_out = complete_decode_step_readback(
                deferred_readback=_deferred_readback,
                new_tokens=new_tokens,
                batch=batch,
                batch_sequences=batch_sequences,
                local_iteration=local_iteration,
                forward_start=forward_start,
                split_t0=_split_t0,
                split_t1=_split_t1,
                torch_device=self.torch_device,
                readback_ring=_readback_ring,
                pending_step=_pending_step,
                new_tokens_pinned=_new_tokens_pinned,
                new_tokens_ready=_new_tokens_ready,
                pending_kv_append_tasks=self._pending_kv_append_tasks,
                step_split=_step_split,
                fwd_ring=_fwd_ring,
                probe=_probe,
                finish_deferred_decode_step=self._finish_deferred_decode_step,
                begin_deferred_decode_step=self._begin_deferred_decode_step,
                flush_deferred_kv_to_host=self._flush_deferred_kv_to_host,
                wait_decode_tokens=self._wait_decode_tokens,
                wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
                cohort_shutdown_requested=self._cohort_shutdown_requested,
                is_sequence_completed=self._is_sequence_completed,
                append_trajectory_tokens=self._append_trajectory_tokens,
                apply_decode_row_token=self._apply_decode_row_token,
            )
            _pending_step = _rb_out.pending_step
            _new_tokens_pinned = _rb_out.new_tokens_pinned
            _rb_control = _rb_out.control
            _rb_ms_delta = _rb_out.forward_ms_delta
            del _rb_out
            if _rb_control == _READBACK_SHUTDOWN:
                self._cohort_shutdown_observed = True
                self._quiesce_decode_for_cohort_shutdown(pending_async_task)
                return decode_uuids, batch
            self._cumulative_forward_ms += _rb_ms_delta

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

