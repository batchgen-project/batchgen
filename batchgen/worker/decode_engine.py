"""Decoupled GPU decode helpers behind explicit parameter and collaborator contracts."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Execute decoupled GPU decode wave orchestration, step replay, "
        "deferred readback/sampling harvest, and page-boundary scheduling "
        "as stateless functions over the DecodeRoundDeps direct "
        "single-writer state owners."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.cuda_graph.buckets",
        "batchgen.eventlog.counters",
        "batchgen.lifespan",
        "batchgen.prefill.batch_order",
        "batchgen.sequence",
        "batchgen.timing",
        "batchgen.worker.admission.boundary_executor",
        "batchgen.worker.admission.boundary_planner",
        "batchgen.worker.admission.context",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.completion",
        "batchgen.worker.decode_profile",
        "batchgen.worker.decode_state",
        "batchgen.worker.deferred_readback",
        "batchgen.worker.gpu_residency",
        "batchgen.worker.graph_runtime",
        "batchgen.worker.indexing",
        "batchgen.worker.kv_capacity_engine",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.phase_runtime",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.rank_context",
        "batchgen.worker.rank_sync_engine",
        "batchgen.worker.sampling_residency",
        "batchgen.worker.sequence_table",
        "batchgen.worker.step_observability_engine",
        "batchgen.worker.step_timing",
        "batchgen.worker.trajectory_store",
        "batchgen.worker.worker_lifecycle_engine",
    ),
    "reads": (
        "batch_sequences[]._lifespan_log",
        "batch_sequences[].advance_one_token",
        "batch_sequences[].current_context_length",
        "batch_sequences[].decoded_length",
        "batch_sequences[].global_idx",
        "batch_sequences[].gpu_pages_allocated",
        "batch_sequences[].log_event",
        "batch_sequences[].original_prompt_length",
        "batch_sequences[].prompt_length",
        "batch_sequences[].repair_context_identity",
        "batch_sequences[].uuid",
        "decode_step_graph.begin_decode_step",
        "decode_step_graph.end_decode_step",
        "decode_step_graph.replay_whole_model_step",
        "deps.admission_queue",
        "deps.async_dma",
        "deps.async_dma.clear_async_load_tensors",
        "deps.async_dma.has_pending_kv_appends",
        "deps.async_dma.reset_round",
        "deps.attn_wrapper",
        "deps.attn_wrapper_base",
        "deps.attn_wrapper_base.current_phase_state",
        "deps.boundary_executor",
        "deps.boundary_planner",
        "deps.boundary_timing_factory",
        "deps.cb_debug",
        "deps.completion_ctx",
        "deps.completion_outlet_factory",
        "deps.core_engine",
        "deps.decision_interval",
        "deps.decode_assert_enabled",
        "deps.decode_graph_bucket_sizes",
        "deps.decode_model_forward",
        "deps.decode_state",
        "deps.decode_state.decode_cache_seqlens_i32.shape",
        "deps.enable_decode_preemption",
        "deps.global_batch",
        "deps.global_batch.get_sequence().uuid",
        "deps.graph_runtime",
        "deps.graph_runtime.cuda_graph_adapter.decode_eager_forward",
        "deps.graph_runtime.whole_model_bucketing.bucket_sizes",
        "deps.host_kv_owner_reports",
        "deps.host_kv_watermark",
        "deps.kv_engine",
        "deps.kv_state",
        "deps.lifecycle",
        "deps.model",
        "deps.model_config",
        "deps.multi_batch_diag",
        "deps.obs",
        "deps.parallel_manager",
        "deps.parallel_manager.on_decode_step_empty",
        "deps.parallel_manager.on_decode_step_metadata",
        "deps.phase_ctx",
        "deps.phase_runtime",
        "deps.phase_state_mod",
        "deps.phase_state_mod.bind_debug",
        "deps.phase_state_mod.bind_decode_entry",
        "deps.phase_state_mod.bind_kv_append",
        "deps.phase_state_mod.bind_step",
        "deps.poll_admissions",
        "deps.query_book",
        "deps.quiesce_decode",
        "deps.rank_ctx",
        "deps.rank_sync",
        "deps.read_debug_values",
        "deps.select_decode_tokens",
        "deps.self_exit",
        "deps.seq_table",
        "deps.seq_table.local_to_uuid.get",
        "deps.sync_seq_metadata_collective",
        "deps.torch_device",
        "deps.traj_store",
        "deps.traj_store.trajectory_book.last_generated_token",
        "deps.weight_passes",
        "deps.whole_model_graphs_requested",
        "event.query",
        "event.synchronize",
        "forward_event_ring.take_summary",
        "fwd_ring.harvest",
        "fwd_ring.take_summary",
        "global_batch.get_sequence",
        "global_batch.get_sequence()._lifespan_log",
        "global_batch.get_sequence()._rep_count",
        "global_batch.get_sequence()._rep_detected",
        "global_batch.get_sequence()._rep_last_token",
        "global_batch.get_sequence().advance_one_token",
        "global_batch.get_sequence().current_context_length",
        "global_batch.get_sequence().decoded_length",
        "global_batch.get_sequence().finish_and_release",
        "global_batch.get_sequence().global_idx",
        "global_batch.get_sequence().gpu_pages_allocated",
        "global_batch.get_sequence().had_initial_gpu_reservation",
        "global_batch.get_sequence().host_pages_allocated",
        "global_batch.get_sequence().log_event",
        "global_batch.get_sequence().max_decode_length",
        "global_batch.get_sequence().prompt_length",
        "global_batch.get_sequence().status",
        "global_batch.get_sequence().uuid",
        "global_batch.get_sequences_by_status",
        "global_batch.has_evicted",
        "global_batch.has_queueing",
        "gpu_manager.auxiliary",
        "gpu_manager.is_initialized",
        "gpu_manager.page_table_gpu_table",
        "gpu_manager.page_table_gpu_table.shape",
        "gpu_manager.page_table_slot_order",
        "gpu_manager.primary",
        "gpu_manager.rebuild_page_table",
        "graph_state.compare_decode_outputs",
        "graph_state.cuda_graph_adapter",
        "graph_state.cuda_graph_adapter.debug_options",
        "graph_state.cuda_graph_adapter.eligibility",
        "graph_state.cuda_graph_adapter.on_decode_step_pre_forward",
        "graph_state.cuda_graph_adapter.prepare_replay_inputs",
        "graph_state.cuda_graph_adapter.stage_post_graph_kv",
        "graph_state.cuda_graph_manager",
        "graph_state.cuda_graph_manager.replay",
        "graph_state.make_batch_state",
        "graph_state.whole_model_graph",
        "local_to_uuid_map.get",
        "new_tokens.shape",
        "new_tokens_pinned.shape",
        "new_tokens_ready.record",
        "parallel_manager.on_decode_step_metadata",
        "pending_async_load_task.wait",
        "pending_async_task.wait",
        "pending_step.local_iteration",
        "phase_state.bind_step",
        "probe.before_replay",
        "probe.begin_round",
        "probe.record",
        "probe.report",
        "probe_adapter.criticality_probe_request",
        "profile_capture.log_suffix",
        "readback_ring.launch",
        "seq._lifespan_log",
        "seq._rep_count",
        "seq._rep_detected",
        "seq._rep_last_token",
        "seq.decoded_length",
        "seq.global_idx",
        "seq.ignore_eos",
        "seq.log_event",
        "seq.max_decode_length",
        "seq.uuid",
        "sequences_with_gpu_kv.drop",
        "sequences_with_gpu_kv.mark_resident",
        "staging_event.record",
        "staging_event.synchronize",
        "step.batch_sequences",
        "step.local_iteration",
        "step.row_active",
        "step_counters.add_step",
        "step_counters.begin_round",
        "step_counters.end_round",
        "step_counters.maybe_emit",
        "timing.barrier_ms",
        "timing.extension_ms",
        "timing.finalize_load_ms",
        "timing.gather_ms",
        "timing.load_alloc_ms",
        "timing.load_launch_ms",
        "timing.load_select_ms",
        "timing.moe_buffer_update_ms",
        "timing.num_completed",
        "timing.num_kv_append_tasks",
        "timing.num_loaded",
        "timing.num_onhold",
        "timing.process_ms",
        "timing.rebuild_ms",
        "timing.sync_decode_uuids_ms",
        "timing.total_active",
        "timing.total_completed_cumulative",
        "timing.total_ms",
        "timing.total_prefilled",
        "timing.wait_async_load_ms",
        "timing.wait_kv_append_ms",
        "torch_mod.cuda",
        "torch_mod.int64",
        "weight_passes.begin",
        "weight_passes.end",
    ),
    "writes": (
        "cache_seqlens_cpu_staging[]",
        "deps.decode_state.cumulative_boundary_ms",
        "deps.decode_state.cumulative_decode_boundaries",
        "deps.decode_state.cumulative_decode_iterations",
        "deps.decode_state.cumulative_forward_ms",
        "deps.decode_state.decode_metadata_batch_key",
        "deps.decode_state.decode_metadata_cpu_seqlens",
        "deps.decode_state.step_counters",
        "seq._rep_count",
        "seq._rep_detected",
        "seq._rep_last_token",
        "seq.eos_reached",
        "timing.barrier_ms",
        "timing.finalize_load_ms",
        "timing.moe_buffer_update_ms",
        "timing.num_kv_append_tasks",
        "timing.rebuild_ms",
        "timing.sync_decode_uuids_ms",
        "timing.total_active",
        "timing.total_completed_cumulative",
        "timing.total_ms",
        "timing.total_prefilled",
        "timing.wait_async_load_ms",
        "timing.wait_kv_append_ms",
    ),
    "writes_via_local": (
        "global_batch.get_sequence()._rep_count",
        "global_batch.get_sequence()._rep_detected",
        "global_batch.get_sequence()._rep_last_token",
        "global_batch.get_sequence().eos_reached",
    ),
    "mutates": (
        "new_tokens_pinned[].copy_()",
    ),
    "orderings": (
        "page-boundary wait for KV append and async loads precedes boundary planning, page-table rebuild, MoE rank-count sync, and the single closing dist.barrier().",
        "deferred decode readback waits on the previous step's CUDA event before consuming pinned token buffers and skips buffer reads when the wait is abandoned.",
        "decode forward replay/eager execution and sampling precede post-graph KV staging and KV-append callback submission.",
        "cumulative decode counters on deps.decode_state advance in step order: iterations at step entry, forward milliseconds after readback, boundary counters after each page boundary.",
    ),
}

import functools
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen import lifespan
from batchgen.cuda_graph.buckets import DecodeWidthExceedsGraphBucketError
from batchgen.eventlog.counters import STEP_COUNTERS_INTERVAL_S, StepCounters
from batchgen.lifespan import SeqEvent
from batchgen.prefill.batch_order import local_indices_to_uuid_order
from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker.completion import CompletionHandler
from batchgen.worker.decode_profile import (
    DecodeProfileCapture,
    open_torch_decode_profiler,
)
from batchgen.worker.deferred_readback import (
    DeferredTokenReadbackError,
    PendingDecodeStep,
    TokenReadbackRing,
    deferred_decode_step_marks,
)
from batchgen.worker.deferred_readback import (
    finish_deferred_decode_step as _finish_deferred_step_impl,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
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
# Force synchronous KV offload (disable deferred flush) for debugging.
BATCHGEN_SYNC_KV = os.environ.get("BATCHGEN_SYNC_KV", "0") == "1"
# Consecutive-token repetition breaker (on by default).
REP_DETECTION = os.environ.get("BATCHGEN_REP_DETECTION", "1") == "1"
# Deferred-token wait: bare event-query spin budget before the pollable wait,
# and the poll interval of the pollable wait (see ``wait_decode_tokens``).
_DECODE_EVENT_SPIN_BUDGET_S = 0.002
_DECODE_EVENT_POLL_INTERVAL_S = 1e-4


def _check_repeating_pattern(token_ids: torch.Tensor, decoded_length: int,
                             min_pattern: int = 2, max_pattern: int = 100,
                             min_count: int = 32) -> bool:
    """Check if the tail of token_ids has a repeating N-gram pattern.

    Scans pattern lengths from min_pattern to max_pattern. Returns True if
    the last (pattern_len * min_count) tokens consist of the same pattern
    repeated min_count times.
    """
    if decoded_length < min_pattern * min_count:
        return False
    max_check = min(max_pattern + 1, decoded_length // min_count + 1)
    for pattern_len in range(min_pattern, max_check):
        is_repeat = True
        for offset in range(pattern_len):
            # Trajectory tokens are a host (CPU int32) tensor, so these scalar
            # reads never synchronize a device stream.
            target = int(token_ids[decoded_length - 1 - offset])
            for rep in range(1, min_count):
                if int(token_ids[decoded_length - 1 - offset - pattern_len * rep]) != target:
                    is_repeat = False
                    break
            if not is_repeat:
                break
        if is_repeat:
            return True
    return False


def _repetition_check_enabled(seq) -> bool:
    """Per-request gate for the repetition breaker.

    ignore_eos declares the content irrelevant and the length contract binding
    (fixed-shape benchmark semantics): the breaker's premise — reclaiming
    capacity from degenerate tokens the caller did not want — is void, so the
    check is disabled for that sequence. Requests without ignore_eos keep the
    breaker unchanged.
    """
    return not seq.ignore_eos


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
    on_async_load_complete,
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
    on_async_load_complete()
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
            post_finalize_slot_order = gpu_manager.page_table_slot_order
            if post_finalize_slot_order is not None:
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
        gpu_table = gpu_manager.page_table_gpu_table
        slot_order = gpu_manager.page_table_slot_order
        if gpu_table is not None and slot_order is not None:
            logging.debug(
                f"Rank {rank}: After rebuild: gpu_table.shape={gpu_table.shape}, "
                f"slot_to_seq_id_len={len(slot_order)}"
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
        gpu_table = gpu_manager.page_table_gpu_table
        slot_order = gpu_manager.page_table_slot_order
        if gpu_table is not None and slot_order is not None:
            if len(slot_order) != len(batch):
                logging.error(
                    f"Rank {rank}: CRITICAL - Page table STILL mismatched at function return! "
                    f"active_slots={len(slot_order)}, batch_size={len(batch)}, "
                    f"gpu_table.shape={tuple(gpu_table.shape)}"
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
    if batch and gpu_manager and gpu_manager.is_initialized:
        post_boundary_slot_order = gpu_manager.page_table_slot_order
        if post_boundary_slot_order is not None:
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
    whole_model_graph_requested: bool,
    install_decode_kv_append_callbacks: Callable[[List[int], list], None],
    nsys_decode_profile_begin_forward: Callable[..., Any],
) -> DecodeStepKvAndProfilingOutcome:
    """Install KV append callbacks, run adapter pre-forward diagnostics, and start forward profiling."""
    install_decode_kv_append_callbacks(batch, batch_sequences)
    adapter = graph_state.cuda_graph_adapter
    if adapter is not None:
        adapter.on_decode_step_pre_forward(
            manager=graph_state.cuda_graph_manager,
            local_bsz=len(batch),
            max_rank_bsz=live_max_rank_bsz,
            rank_counts=live_rank_counts,
            gpu_kv_manager=gpu_manager,
            decode_iter=cumulative_decode_iterations,
            rank=rank,
            graph_required=bool(whole_model_graph_requested),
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
    weight_passes: Any,
    decode_step_graph: Any,
    sampling_residency: Any,
    probe: Any,
    whole_model_graph_requested: bool,
    assert_decode_step_within_graph_buckets: Callable[[int], None],
    read_decode_max_seqlen: Callable[[], int],
    read_decode_cache_seqlens: Callable[[], Any],
    read_decode_position_ids: Callable[[], Any],
    read_decode_cur_batch: Callable[[], Any],
    warn_decode_graph_span_exceeded: Callable[[int, int], None],
    decode_whole_model_segment_name: Callable[[], str],
    select_tokens: Callable[..., Any],
    decode_model_forward: Callable[[Any], Any],
    nsys_decode_profile_end_forward: Callable[[Any], None],
) -> DecodeStepForwardOutcome:
    """Execute one decode forward (adapter CUDA graph replay or eager), sampling, and KV staging."""
    probe_tag = None
    assert_decode_step_within_graph_buckets(max_bs)
    adapter = graph_state.cuda_graph_adapter
    manager = graph_state.cuda_graph_manager
    batch_size = len(batch)
    use_graph = False
    adapter_batch_state = None
    adapter_decision = None
    if adapter is not None and (
        (graph_state.whole_model_graph and manager is not None)
        or whole_model_graph_requested
    ):
        adapter_batch_state = graph_state.make_batch_state(
            local_bsz=batch_size,
            max_rank_bsz=max_bs,
            rank_token_counts=all_rank_counts,
            cache_seqlens=read_decode_cache_seqlens(),
            position_ids=read_decode_position_ids(),
            max_seqlen=read_decode_max_seqlen(),
            cur_batch_sequence_ids=read_decode_cur_batch(),
            gpu_kv_manager=gpu_manager,
            decode_iter=local_iteration,
            input_ids=new_tokens,
            device=torch_device,
            graph_required=bool(whole_model_graph_requested),
        )
        adapter_decision = adapter.eligibility(adapter_batch_state)
        if (
            adapter_decision.mode.value == "whole_model"
            and graph_state.whole_model_graph
            and manager is not None
        ):
            use_graph = True
        elif adapter_decision.span_exceeded is not None:
            warn_decode_graph_span_exceeded(*adapter_decision.span_exceeded)
        elif adapter_decision.fail_on_eager:
            raise RuntimeError(
                "Whole-model CUDA graph was required but no replayable "
                "whole-model graph is available for this decode step "
                f"(bucket={adapter_decision.bucket}, reason={adapter_decision.reason})"
            )

    if use_graph:
        wm_seg_name = decode_whole_model_segment_name()
        dbg = adapter.debug_options(adapter_batch_state)
        replay_inputs = adapter.prepare_replay_inputs(
            decision=adapter_decision,
            batch_state=adapter_batch_state,
            segment_name=wm_seg_name,
        )
        if probe is not None:
            probe_tag = probe.before_replay(local_iteration)
        timing_items = {}
        if dbg.timing:
            torch.cuda.synchronize(torch_device)
            replay_start = time.perf_counter()
        graph_out = manager.replay(
            wm_seg_name,
            adapter_decision.bucket if adapter_decision.bucket is not None else max_bs,
            **replay_inputs,
        )
        if dbg.timing:
            torch.cuda.synchronize(torch_device)
            timing_items["replay_ms"] = (
                time.perf_counter() - replay_start
            ) * 1000.0
        logits = graph_out["logits"][:batch_size]
        if dbg.compare_against_eager:
            graph_cmp = {}
            for k, v in graph_out.items():
                vs = v[:batch_size]
                if k.startswith("probe_layer_") and k.endswith("_hidden"):
                    idx = int(k[len("probe_layer_"):-len("_hidden")])
                    graph_cmp[f"hidden_states_layer_{idx}"] = vs
                else:
                    graph_cmp[k] = vs
            if dbg.timing:
                torch.cuda.synchronize(torch_device)
                eager_start = time.perf_counter()
            report = graph_state.compare_decode_outputs(
                adapter=adapter,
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
            if dbg.timing:
                torch.cuda.synchronize(torch_device)
                timing_items["eager_ms"] = (
                    time.perf_counter() - eager_start
                ) * 1000.0
            log_fn = logging.info if report.passed else logging.error
            log_fn(
                "[DECODE_GRAPH_COMPARE] segment=%s rank=%s bucket=%s batch=%s "
                "status=%s max_abs=%.6g max_rel=%.6g mismatched=%s probes=%s",
                wm_seg_name,
                rank,
                adapter_decision.bucket,
                batch_size,
                "OK" if report.passed else "MISMATCH",
                report.max_abs,
                report.max_rel,
                report.mismatched_keys,
                report.probe_results,
            )
        new_tokens_out = select_tokens(
            logits,
            batch_sequences,
            residency=sampling_residency,
            batch_rows=batch,
        )
        if dbg.timing:
            offload_start = time.perf_counter()
        adapter.stage_post_graph_kv(
            decision=adapter_decision,
            batch_state=adapter_batch_state,
            graph_outputs=graph_out,
        )
        if dbg.timing:
            timing_items["offload_callback_ms"] = (
                time.perf_counter() - offload_start
            ) * 1000.0
            logging.info(
                "[DECODE_GRAPH_TIMING] segment=%s rank=%s bucket=%s batch=%s "
                "replay_ms=%.3f eager_ms=%.3f offload_callback_ms=%.3f compare=%s",
                wm_seg_name,
                rank,
                adapter_decision.bucket,
                batch_size,
                timing_items.get("replay_ms", -1.0),
                timing_items.get("eager_ms", -1.0),
                timing_items.get("offload_callback_ms", -1.0),
                dbg.compare_against_eager,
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
        new_tokens_out = select_tokens(
            step_logits[:, -1, :],
            batch_sequences,
            residency=sampling_residency,
            batch_rows=batch,
        )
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
    has_pending_kv_appends: Callable[[], bool],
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

    if cohort_shutdown_requested():
        return DecodeStepReadbackOutcome(
            control=_READBACK_SHUTDOWN,
            pending_step=pending_step,
            new_tokens_pinned=new_tokens_pinned,
            forward_ms_delta=0.0,
        )

    if has_pending_kv_appends():
        outcome = wait_pending_kv_append_tasks(
            defer_errors=True, cohort_shutdown_probe=cohort_shutdown_requested,
        )
        if getattr(outcome, "aborted_for_shutdown", False):
            return DecodeStepReadbackOutcome(
                control=_READBACK_SHUTDOWN,
                pending_step=pending_step,
                new_tokens_pinned=new_tokens_pinned,
                forward_ms_delta=0.0,
            )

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


def resolve_decode_step_rank_batch_size(
    *,
    batch: List[int],
    whole_model_graph: bool,
    whole_model_graph_requested: bool,
    current_decode_rank_token_counts: Any,
    current_decode_local_batch_size: int,
    current_decode_max_rank_batch_size: int,
    sync_decode_moe_rank_counts: Callable[..., int],
) -> tuple[int, Any, bool]:
    """Resolve the step's global max rank batch size and whether counts refreshed."""
    synced = False
    if whole_model_graph or whole_model_graph_requested:
        all_rank_counts = current_decode_rank_token_counts
        cached_local_bsz = int(current_decode_local_batch_size)
        max_bs = int(current_decode_max_rank_batch_size or 0)
        if all_rank_counts is None or max_bs <= 0 or cached_local_bsz != len(batch):
            max_bs = sync_decode_moe_rank_counts(
                batch,
                reason="decode_step_batch_change",
            )
            synced = True
        max_bs = max(int(max_bs), 1)
    else:
        max_bs = max(len(batch), 1)
        all_rank_counts = None
    return max_bs, all_rank_counts, synced


@dataclass(frozen=True, slots=True)
class DecodeAttentionMetadataOutcome:
    cache_view: Any
    position_view: Any
    batch_key: Tuple[int, ...]
    cpu_seqlens: Tuple[int, ...]
    staging_event: Any


def bind_decode_attention_metadata(
    batch_sequences: List[SequenceEntry],
    cache_seqlens: List[int],
    *,
    cache_seqlens_i32: Any,
    position_ids_i64: Any,
    cache_seqlens_cpu_staging: Any,
    prev_batch_key: Any,
    prev_cpu_seqlens: Any,
    staging_event: Any,
    torch_device: Any,
    deferred_readback: Optional[bool] = None,
    torch_mod: Any = torch,
) -> DecodeAttentionMetadataOutcome:
    """Bind cache_seqlens/position_ids while avoiding steady-state HtoD copies."""
    batch_size = len(cache_seqlens)
    batch_key = tuple(seq.global_idx for seq in batch_sequences)
    cache_seqlens_key = tuple(int(v) for v in cache_seqlens)
    can_advance_on_device = (
        prev_batch_key == batch_key
        and prev_cpu_seqlens is not None
        and len(prev_cpu_seqlens) == batch_size
        and all(cur == prev + 1 for cur, prev in zip(cache_seqlens_key, prev_cpu_seqlens))
    )

    cache_view = cache_seqlens_i32[:batch_size]
    position_view = position_ids_i64[:batch_size]

    if can_advance_on_device:
        cache_view.add_(1)
        position_view.add_(1)
    else:
        _deferred = (
            DECODE_DEFERRED_TOKEN_READBACK
            if deferred_readback is None
            else bool(deferred_readback)
        )
        if _deferred:
            if staging_event is not None:
                staging_event.synchronize()
        for i, value in enumerate(cache_seqlens_key):
            cache_seqlens_cpu_staging[i] = value
        cache_view.copy_(cache_seqlens_cpu_staging[:batch_size], non_blocking=True)
        if _deferred:
            if staging_event is None:
                staging_event = torch_mod.cuda.Event()
            staging_event.record(torch_mod.cuda.current_stream(torch_device))
        position_view[:, 0].copy_(cache_view.to(dtype=torch_mod.int64))
        position_view.sub_(1)

    return DecodeAttentionMetadataOutcome(
        cache_view=cache_view,
        position_view=position_view,
        batch_key=batch_key,
        cpu_seqlens=cache_seqlens_key,
        staging_event=staging_event,
    )


def bind_decode_attention_metadata_for_graph_config(
    local_decode_indices: List[int],
    *,
    global_batch: Any,
    local_to_uuid_map: Mapping[int, str],
    torch_device: Any,
    parallel_manager: Any,
    model_config: Any,
    phase_state: Any,
    attn_wrapper: Any,
    attn_wrapper_base: Any,
    bind_decode_attention_metadata_fn: Callable[[List[SequenceEntry], List[int]], Tuple[Any, Any]],
    local_indices_to_global_seq_ids: Callable[[List[int]], List[int]],
    get_cuda_graph_gpu_manager: Callable[[], Any],
) -> None:
    """Bind decode metadata before configure-time CUDA graph capture."""
    if local_decode_indices:
        batch_sequences = [
            global_batch.get_sequence(local_to_uuid_map[idx])
            for idx in local_decode_indices
        ]
        cache_seqlens = []
        for seq in batch_sequences:
            expected = seq.original_prompt_length + seq.decoded_length
            ctx_len = seq.current_context_length
            if ctx_len != expected:
                ctx_len = seq.repair_context_identity()
            cache_seqlens.append(ctx_len)
        cache_view, position_view = bind_decode_attention_metadata_fn(
            batch_sequences,
            cache_seqlens,
        )
        max_ctx = max(cache_seqlens)
        cur_batch = local_indices_to_global_seq_ids(local_decode_indices)
    else:
        cache_view = torch.zeros((0,), dtype=torch.int32, device=torch_device)
        position_view = torch.zeros((0, 1), dtype=torch.int64, device=torch_device)
        max_ctx = 0
        cur_batch = []

    phase_state.bind_step(
        attn_wrapper,
        attention_mask=None,
        cache_seqlens=cache_view,
        position_ids=position_view,
        max_seqlen=max_ctx,
        cur_batch=cur_batch,
    )
    phase_state.bind_step(
        attn_wrapper_base,
        attention_mask=None,
        cache_seqlens=cache_view,
        position_ids=position_view,
        max_seqlen=max_ctx,
        cur_batch=cur_batch,
    )
    parallel_manager.on_decode_step_metadata(
        cache_view,
        getattr(model_config, "index_topk", None),
    )
    gpu_manager = get_cuda_graph_gpu_manager()
    if gpu_manager is not None and cur_batch:
        manager = getattr(gpu_manager, "primary", gpu_manager)
        page_manager = getattr(manager, "_gpu_page_table_manager", None)
        if page_manager is not None:
            slot_order = list(page_manager.slot_to_seq_id) if page_manager.slot_to_seq_id else []
            if slot_order != cur_batch:
                manager.rebuild_page_table(cur_batch)


def bind_decode_entry_model_state(
    deps: "DecodeRoundDeps",
    gpu_manager: Any,
    worker_view: Any,
    scale_dict: Any,
    past_key_states: Any,
    past_value_states: Any,
    batch: List[int],
) -> None:
    """Bind KV managers, host views, and entry batch order to attention wrappers."""
    rank = deps.rank_ctx.rank
    host_paged_kv_worker_view_aux = deps.kv_state.host_paged_kv_worker_view_aux
    cb_debug = deps.cb_debug
    # Mirrors ``isinstance(gpu_manager, DualKVCacheCoordinator)`` without the
    # native kv_cache import: only the dual coordinator exposes both arms.
    is_dual_kv = (
        gpu_manager is not None
        and hasattr(gpu_manager, "primary")
        and hasattr(gpu_manager, "auxiliary")
    )
    phase_state = deps.phase_state_mod
    attn_wrapper = deps.attn_wrapper
    attn_wrapper_base = deps.attn_wrapper_base
    local_indices_to_global_seq_ids = functools.partial(
        local_indices_to_global_seq_ids_for_round, deps
    )
    phase_state.bind_decode_entry(
        attn_wrapper,
        gpu_paged_kv_manager=gpu_manager,
        host_paged_kv_worker_view=worker_view,
        scale=scale_dict,
        past_key_states=past_key_states,
    )
    phase_state.bind_step(
        attn_wrapper,
        cur_batch=local_indices_to_global_seq_ids(batch) if batch else [],
    )

    if is_dual_kv:
        phase_state.bind_decode_entry(
            attn_wrapper_base,
            gpu_paged_kv_manager=gpu_manager.primary,
            gpu_paged_kv_manager_aux=gpu_manager.auxiliary,
        )
    else:
        phase_state.bind_decode_entry(
            attn_wrapper_base,
            gpu_paged_kv_manager=gpu_manager,
            gpu_paged_kv_manager_aux=None,
        )
    phase_state.bind_decode_entry(
        attn_wrapper_base,
        host_paged_kv_worker_view=worker_view,
        host_paged_kv_worker_view_aux=host_paged_kv_worker_view_aux,
    )
    phase_state.bind_step(
        attn_wrapper_base,
        cur_batch=attn_wrapper_base.current_phase_state().cur_batch,
    )

    entry_slot_order = gpu_manager.page_table_slot_order if gpu_manager is not None else None
    if entry_slot_order is not None:
        _entry_cur_batch = attn_wrapper_base.current_phase_state().cur_batch
        entry_cur_batch = list(_entry_cur_batch) if _entry_cur_batch else []
        if entry_slot_order != entry_cur_batch:
            logging.error(
                f"Rank {rank}: ORDER MISMATCH at decoding_continuous entry: "
                f"slot_to_seq_id={entry_slot_order[:5]}{'...' if len(entry_slot_order) > 5 else ''} "
                f"(len={len(entry_slot_order)}), "
                f"cur_batch={entry_cur_batch[:5]}{'...' if len(entry_cur_batch) > 5 else ''} "
                f"(len={len(entry_cur_batch)}). Rebuilding page table..."
            )
            if entry_cur_batch:
                gpu_manager.rebuild_page_table(entry_cur_batch)
                logging.info(f"Rank {rank}: Page table rebuilt to match cur_batch order")
        elif cb_debug:
            logging.debug(
                f"Rank {rank}: decoding_continuous entry OK. "
                f"batch_size={len(batch)}, cur_batch={entry_cur_batch[:5]}"
                f"{'...' if len(entry_cur_batch) > 5 else ''}"
            )


def rebind_decode_replay_model_metadata(
    deps: "DecodeRoundDeps",
    batch_sequences: List[SequenceEntry],
    cache_seqlens: List[int],
    max_ctx: int,
    batch: List[int],
    new_tokens: Any,
    page_table_verified: bool,
    gpu_manager: Any,
) -> Tuple[Any, bool]:
    """Rebind per-step decode replay metadata and verify page-table slot order.

    Returns ``(new_tokens, page_table_verified)``. An empty batch resets the
    decode metadata advance cache on ``deps.decode_state`` in place.
    """
    rank = deps.rank_ctx.rank
    torch_device = deps.torch_device
    parallel_manager = deps.parallel_manager
    model_config = deps.model_config
    phase_state = deps.phase_state_mod
    attn_wrapper = deps.attn_wrapper
    attn_wrapper_base = deps.attn_wrapper_base
    bind_decode_attention_metadata_fn = functools.partial(
        bind_decode_attention_metadata_for_round, deps
    )
    rebuild_input_tokens_fn = functools.partial(rebuild_input_tokens, deps)
    local_indices_to_global_seq_ids = functools.partial(
        local_indices_to_global_seq_ids_for_round, deps
    )
    if batch:
        phase_state.bind_step(
            attn_wrapper,
            attention_mask=None,
        )
        (
            decode_cache_seqlens_view,
            decode_position_ids_view,
        ) = bind_decode_attention_metadata_fn(batch_sequences, cache_seqlens)
        phase_state.bind_step(
            attn_wrapper,
            cache_seqlens=decode_cache_seqlens_view,
            position_ids=decode_position_ids_view,
            max_seqlen=max_ctx,
        )

        _bound_state = attn_wrapper_base.current_phase_state()
        phase_state.bind_step(
            attn_wrapper_base,
            attention_mask=None,
            cache_seqlens=_bound_state.cache_seqlens,
            position_ids=_bound_state.position_ids,
            max_seqlen=max_ctx,
        )

        parallel_manager.on_decode_step_metadata(
            _bound_state.cache_seqlens,
            getattr(model_config, "index_topk", None),
        )

        if new_tokens.shape[0] != len(batch):
            new_tokens = rebuild_input_tokens_fn(batch)
    else:
        phase_state.bind_step(
            attn_wrapper,
            attention_mask=None,
            position_ids=torch.zeros((0, 1), dtype=torch.int64, device=torch_device),
            cache_seqlens=torch.zeros((0,), dtype=torch.int32, device=torch_device),
            max_seqlen=0,
            cur_batch=[],
        )
        new_tokens = torch.zeros((0, 1), dtype=torch.int64, device=torch_device)
        _bound_state = attn_wrapper_base.current_phase_state()
        phase_state.bind_step(
            attn_wrapper_base,
            attention_mask=None,
            position_ids=_bound_state.position_ids,
            cache_seqlens=_bound_state.cache_seqlens,
            max_seqlen=0,
            cur_batch=[],
        )
        parallel_manager.on_decode_step_empty()
        # Empty step: the device-side +1 advance cache no longer matches any
        # row set, so the next non-empty bind must restage from the CPU.
        deps.decode_state.decode_metadata_batch_key = None
        deps.decode_state.decode_metadata_cpu_seqlens = None

    if batch:
        phase_state.bind_step(
            attn_wrapper,
            cur_batch=local_indices_to_global_seq_ids(batch),
        )
        phase_state.bind_step(
            attn_wrapper_base,
            cur_batch=attn_wrapper_base.current_phase_state().cur_batch,
        )

        if not page_table_verified:
            slot_order = gpu_manager.page_table_slot_order if gpu_manager is not None else None
            if slot_order is not None:
                batch_global_order = attn_wrapper_base.current_phase_state().cur_batch
                if slot_order != batch_global_order:
                    gpu_manager.rebuild_page_table(batch_global_order)
                    for seq in batch_sequences:
                        seq.log_event(
                            SeqEvent.PAGE_REBUILD,
                            rank,
                            f"batch_size={len(batch)}",
                        )
            page_table_verified = True

    return new_tokens, page_table_verified


@dataclass(frozen=True)
class DecodeRoundDeps:
    """Direct single-writer state owners and engines for decoupled decode.

    One frozen bundle per decode phase, built by the orchestrator at
    decode-phase entry. Every function in this module takes ``deps`` and
    reaches state through its single-writer owners (``decode_state``,
    ``kv_state``, ``graph_runtime``, ``phase_runtime``, ``seq_table``,
    ``traj_store``, ``prefix_reuse``, ``async_dma``) and collaborating
    engines — never through a worker reference. Exactly four orchestrator
    hooks remain: ``decode_model_forward``, ``select_decode_tokens``,
    ``poll_admissions``, and ``read_debug_values``.
    """

    # Immutable rank/config facts & composition-root handles
    rank_ctx: Any
    torch_device: Any
    decision_interval: int
    model: Any
    model_config: Any
    engine_config: Any
    parallel_manager: Any
    core_engine: Any
    global_batch: Any
    query_book: Any
    admission_queue: Any
    # The decode phase's held admission context (DecodePhaseContext), frozen
    # at phase entry; the direct-owner engine APIs key off it.
    phase_ctx: Any
    # Single-writer state owners (mutated in place; no Outcome writebacks)
    decode_state: Any
    kv_state: Any
    graph_runtime: Any
    phase_runtime: Any
    seq_table: Any
    traj_store: Any
    prefix_reuse: Any
    async_dma: Any
    # Collaborating engines
    kv_engine: Any
    rank_sync: Any
    obs: Any
    lifecycle: Any
    weight_passes: Any
    # Sibling-engine MODULE collaborators, injected so this module keeps zero
    # runtime imports of its import-cycle siblings (the modules import this
    # one's dispatch seams and env flags at their own import time).
    boundary_planner: Any  # batchgen.worker.admission.boundary_planner module
    boundary_executor: Any  # batchgen.worker.admission.boundary_executor module
    # Injected sibling-engine functions/factories (same zero-runtime-import
    # rule): async_dma_channel.quiesce_decode_for_cohort_shutdown,
    # rank_sync_engine.sync_sequence_metadata, and continuous_batching's
    # host_kv_owner_reports / FastBoundaryTimingStats.
    quiesce_decode: Callable[..., Any]
    sync_seq_metadata_collective: Callable[..., Any]
    host_kv_owner_reports: Any
    boundary_timing_factory: Callable[[], Any]
    completion_ctx: Any
    completion_outlet_factory: Callable[[], Any]
    # Process-wide wrapper seam (injected for CPU unit testability)
    phase_state_mod: Any
    attn_wrapper: Any
    attn_wrapper_base: Any
    # True model/orchestrator hooks (the ONLY four)
    decode_model_forward: Callable[..., Any]
    select_decode_tokens: Callable[..., Any]
    poll_admissions: Callable[[], Any]
    read_debug_values: Callable[[], Optional[dict]]
    # Deployment-static decode configuration facts
    enable_decode_preemption: bool = True
    host_kv_watermark: int = 0
    whole_model_graphs_requested: bool = False
    decode_graph_bucket_sizes: Tuple[int, ...] = ()
    # Debug / diagnostic toggles
    decode_assert_enabled: bool = False
    multi_batch_diag: bool = False
    cb_debug: bool = False
    # Process self-exit seam (defaults to os._exit; injectable for unit tests)
    self_exit: Callable[[int], Any] = os._exit


# --------------------------------------------------------------------------
# Index / completion / trajectory direct-owner helpers
# --------------------------------------------------------------------------


def _index_lookup_request(deps: DecodeRoundDeps) -> IndexLookupRequest:
    return IndexLookupRequest(
        rank=deps.rank_ctx.rank,
        local_to_uuid=deps.seq_table.local_to_uuid,
        uuid_to_local=deps.seq_table.uuid_to_local,
        global_batch=deps.global_batch,
    )


def local_indices_to_global_seq_ids_for_round(
    deps: DecodeRoundDeps, local_indices: List[int]
) -> List[int]:
    return IndexManager.local_indices_to_global_seq_ids(
        _index_lookup_request(deps), local_indices
    )


def debug_sequences_for_decode_uuids(deps: DecodeRoundDeps, decode_uuids) -> list:
    if deps.global_batch is None:
        return []
    sequences = []
    for uuid in decode_uuids or []:
        seq = deps.global_batch.get_sequence(uuid)
        if seq is not None:
            sequences.append(seq)
    return sequences


def is_sequence_completed_for_round(deps: DecodeRoundDeps, seq) -> bool:
    return CompletionHandler.is_sequence_completed(deps.completion_ctx, seq)


def should_stop_at_eos_for_round(deps: DecodeRoundDeps, token_id: int, seq) -> bool:
    # A per-request ignore_eos keeps the EOS token from marking the sequence
    # done at the source, so every reader of eos_reached agrees.
    return CompletionHandler.should_stop_at_eos(
        deps.completion_ctx, token_id, getattr(seq, "ignore_eos", False)
    )


def append_decode_trajectory_tokens(
    deps: DecodeRoundDeps, sequences, token_ids
) -> None:
    """Append one host-side token per live row through the trajectory store."""
    deps.traj_store.append_tokens_for_batch(
        sequences,
        token_ids,
        rank_ctx=deps.rank_ctx,
        batch_logprobs=deps.decode_state.batch_logprobs,
    )


def apply_decode_row_token(
    deps: DecodeRoundDeps, seq, token_id: int, row: int, local_iteration: int
) -> None:
    """Token-dependent per-row decode bookkeeping for one live row.

    The caller has already advanced ``decoded_length`` /
    ``current_context_length`` for this step and appended ``token_id`` to
    the trajectory book. This is the single implementation of the
    per-step stop semantics (EOS, length limit, repetition breaker) for
    both the undeferred and the deferred decode step.
    """
    rank = deps.rank_ctx.rank
    if BATCHGEN_MULTI_BATCH_DIAG and rank == 0 and local_iteration <= 3 and row < 10:
        logging.info(
            f"[MULTI_DIAG] iter={local_iteration} seq={seq.uuid[:8]} "
            f"decoded_len={seq.decoded_length} token={token_id}"
        )
    if should_stop_at_eos_for_round(deps, token_id, seq):
        seq.eos_reached = True

    if seq.decoded_length >= seq.max_decode_length:
        seq.eos_reached = True

    # Repetition detection: consecutive same-token check (BATCHGEN_REP_DETECTION=1)
    if REP_DETECTION and not seq._rep_detected and _repetition_check_enabled(seq):
        if token_id == seq._rep_last_token:
            seq._rep_count += 1
            if seq._rep_count >= 32:
                seq._rep_detected = True
                seq.eos_reached = True
                seq.log_event(SeqEvent.REPETITION, rank,
                    f"token={token_id}, count={seq._rep_count}")
                lifespan.dump_lifespan(seq.uuid, seq.global_idx,
                    seq._lifespan_log, "REPETITION")
                logging.warning(
                    f"Rank {rank}: REPETITION {seq.uuid} gid={seq.global_idx} "
                    f"token={token_id} x{seq._rep_count} at decoded_len={seq.decoded_length}"
                )
        else:
            seq._rep_last_token = token_id
            seq._rep_count = 1
        # Variable-length N-gram pattern check (every 64 tokens)
        if not seq._rep_detected and seq.decoded_length >= 6 and seq.decoded_length % 64 == 0:
            _dl = seq.decoded_length
            _tokens = deps.traj_store.decoded_tokens_for_sequence(seq.uuid)
            if _check_repeating_pattern(_tokens, _dl):
                seq._rep_detected = True
                seq.eos_reached = True
                logging.warning(
                    f"Rank {rank}: REPETITION (ngram) {seq.uuid} "
                    f"gid={seq.global_idx} at decoded_len={_dl}"
                )


# --------------------------------------------------------------------------
# Deferred token readback (single owner of the decode_tokens_unread latch)
# --------------------------------------------------------------------------


def require_decode_tokens_read(deps: DecodeRoundDeps, where: str) -> None:
    """Fail loud if a host-token consumer runs ahead of the deferred readback.

    Under DECODE_DEFERRED_TOKEN_READBACK the last launched decode step's
    tokens are not in the trajectory book yet. Anything that reads host
    tokens or makes a decision from them (input-id rebuild, the page
    boundary planner) must drain that step first; reaching here with one
    pending is a loop-ordering bug, never something to paper over.
    """
    if deps.decode_state.decode_tokens_unread:
        raise DeferredTokenReadbackError(
            f"Rank {deps.rank_ctx.rank}: {where} needs this rank's host "
            "tokens, but the last decode step's sampled-token readback is still "
            "deferred; the decode loop must drain the pending step first"
        )


def wait_decode_tokens(deps: DecodeRoundDeps, event) -> str:
    """Wait for a decode step's sampled-token readback, pollably.

    Unarmed — no cohort-shutdown probe on the rank-sync engine, i.e. every
    path that never serves a worker pool — this IS the legacy
    ``event.synchronize()`` and nothing else. Armed, a bare query spin
    bounded by ``_DECODE_EVENT_SPIN_BUDGET_S`` keeps the hot path cheap,
    then the poll proper reads the probe BEFORE the event every iteration:
    the event may never fire, so a teardown that is already requested must
    not be made to wait for it.

    Returns ``_DECODE_WAIT_COMPLETED`` — identical semantics to
    ``synchronize()`` returning — or ``_DECODE_WAIT_ABANDONED``. The caller
    must read none of the step's outputs on ABANDONED.
    """
    probe = deps.rank_sync._cohort_shutdown_probe_value
    if probe is None:
        event.synchronize()
        return _DECODE_WAIT_COMPLETED
    spin_until = time.perf_counter() + _DECODE_EVENT_SPIN_BUDGET_S
    while True:
        if event.query():
            return _DECODE_WAIT_COMPLETED
        if time.perf_counter() >= spin_until:
            break
    while True:
        if probe():
            return _DECODE_WAIT_ABANDONED
        if event.query():
            return _DECODE_WAIT_COMPLETED
        time.sleep(_DECODE_EVENT_POLL_INTERVAL_S)


def begin_deferred_decode_step(
    deps: DecodeRoundDeps,
    batch: List[int],
    batch_sequences: List[SequenceEntry],
    slot: int,
    bs: int,
    local_iteration: int,
) -> PendingDecodeStep:
    """Token-independent half of a launched step's bookkeeping.

    Decides the live rows exactly where the undeferred step does (after the
    previous step's tokens were consumed, before this step's) and advances
    them by one, so the next step's setup reads the same context lengths
    the undeferred loop would give it. The token value is not needed for
    any of this.
    """
    row_active = [
        not is_sequence_completed_for_round(deps, seq) for seq in batch_sequences
    ]
    for seq, live in zip(batch_sequences, row_active):
        if not live:
            continue
        seq.advance_one_token()
    deps.decode_state.update_batch_sizing(tokens_unread=1)
    return PendingDecodeStep(
        slot=slot,
        bs=bs,
        batch=list(batch),
        batch_sequences=list(batch_sequences),
        row_active=row_active,
        local_iteration=local_iteration,
    )


def consume_deferred_decode_tokens(
    deps: DecodeRoundDeps, step: PendingDecodeStep, token_ids: List[int]
) -> None:
    """Token-dependent half: trajectory append and stop decisions."""
    if len(token_ids) < len(step.batch_sequences):
        raise RuntimeError(
            f"decode sampled {len(token_ids)} tokens for "
            f"{len(step.batch_sequences)} rows"
        )
    # [COMPLETED_ROW_SKIP] with the mask decided at launch: completion
    # must not be re-evaluated here, the advance already moved the rows.
    append_decode_trajectory_tokens(
        deps,
        [seq for seq, live in zip(step.batch_sequences, step.row_active) if live],
        [tok for tok, live in zip(token_ids, step.row_active) if live],
    )
    for i, seq in enumerate(step.batch_sequences):
        if not step.row_active[i]:
            continue
        apply_decode_row_token(deps, seq, token_ids[i], i, step.local_iteration)


def finish_deferred_decode_step(
    deps: DecodeRoundDeps,
    step: PendingDecodeStep,
    ring: TokenReadbackRing,
    *,
    overlapped: bool,
    marks: Optional[List[float]] = None,
) -> str:
    status = _finish_deferred_step_impl(
        step, ring, overlapped=overlapped, marks=marks,
        perf_counter=time.perf_counter,
        wait_decode_tokens=functools.partial(wait_decode_tokens, deps),
        cohort_shutdown_requested=functools.partial(cohort_shutdown_requested, deps),
        async_dma=deps.async_dma,
        wait_pending_kv_append_tasks=functools.partial(
            wait_pending_kv_append_tasks, deps
        ),
        consume_deferred_decode_tokens=functools.partial(
            consume_deferred_decode_tokens, deps
        ),
    )
    if status == _DECODE_WAIT_COMPLETED:
        deps.decode_state.update_batch_sizing(tokens_unread=0)
    return status


def rebuild_input_tokens(deps: DecodeRoundDeps, batch: List[int]) -> torch.Tensor:
    """Build input tokens from each sequence's last decoded position."""
    require_decode_tokens_read(deps, "rebuild_input_tokens")
    if not batch:
        return torch.empty((0, 1), dtype=torch.int64, device=deps.torch_device)

    tokens = []
    local_to_uuid = deps.seq_table.local_to_uuid
    book = deps.traj_store.trajectory_book
    for local_idx in batch:
        uuid = local_to_uuid.get(local_idx)
        if uuid is None:
            continue
        seq = deps.global_batch.get_sequence(uuid)
        if seq is None:
            continue
        if book is None:
            continue
        # Use the turn ledger: later user prompts make the latest generated
        # token non-contiguous with the original prompt boundary.
        token = book.last_generated_token(
            deps.traj_store.slot_for(seq.uuid)
        ).to(dtype=torch.int64).view(1, 1)
        tokens.append(token)

    result = (
        torch.cat(tokens, dim=0).to(deps.torch_device)
        if tokens
        else torch.empty((0, 1), dtype=torch.int64, device=deps.torch_device)
    )

    if result.shape[0] != len(batch):
        logging.error(
            f"Rank {deps.rank_ctx.rank}: rebuild_input_tokens MISMATCH: "
            f"batch_size={len(batch)}, result_size={result.shape[0]}, "
            f"tokens_collected={len(tokens)}"
        )

    return result


# --------------------------------------------------------------------------
# Lifecycle / rank-sync / observability delegations
# --------------------------------------------------------------------------


def feed_watchdog(deps: DecodeRoundDeps) -> None:
    deps.lifecycle.feed_watchdog()


def feed_decode_watchdog(deps: DecodeRoundDeps) -> None:
    deps.lifecycle.feed_decode_watchdog()


def enable_decode_watchdog(deps: DecodeRoundDeps) -> None:
    deps.lifecycle.enable_decode_watchdog()


def disable_decode_watchdog(deps: DecodeRoundDeps) -> None:
    deps.lifecycle.disable_decode_watchdog()


def cohort_shutdown_requested(deps: DecodeRoundDeps) -> bool:
    return deps.rank_sync._cohort_shutdown_requested()


def handle_decode_cohort_shutdown(
    deps: DecodeRoundDeps, pending_async_task
) -> None:
    """Mark the shutdown observed and quiesce local in-flight decode work."""
    deps.rank_sync.mark_cohort_shutdown_observed()
    effective_async_task = (
        pending_async_task
        if pending_async_task is not None
        else deps.async_dma.pending_async_load_task
    )
    outcome = deps.quiesce_decode(
        deps.rank_sync,
        rank=deps.rank_ctx.rank,
        torch_device=deps.torch_device,
        pending_kv_append_tasks=deps.async_dma.pending_kv_append_tasks,
        pending_async_task=effective_async_task,
        wait_pending_kv_append_tasks=functools.partial(
            wait_pending_kv_append_tasks, deps
        ),
        disable_decode_watchdog=functools.partial(disable_decode_watchdog, deps),
        take_deferred_wait_errors=deps.async_dma.take_deferred_wait_errors,
        on_async_load_drained=deps.async_dma.clear_async_load_tensors,
    )
    if outcome.self_exit_required:
        deps.self_exit(
            deps.rank_sync.self_exit_on_quiesce_deadline(
                rank=deps.rank_ctx.rank, diagnostics=outcome.diagnostics
            )
        )


def publish_decode_round_obs(deps: DecodeRoundDeps, step_counters) -> None:
    deps.decode_state.update_batch_sizing(tokens_unread=0)
    deps.decode_state.step_counters = step_counters


def warn_sampling_bad_rows_for_round(deps: DecodeRoundDeps, residency) -> None:
    deps.obs._warn_sampling_bad_rows(residency)


def warn_decode_graph_span_exceeded_for_round(
    deps: DecodeRoundDeps, step_max_seqlen: int, span: int
) -> None:
    deps.obs._warn_decode_graph_span_exceeded(
        deps.phase_ctx, step_max_seqlen, span, graph_state=deps.graph_runtime
    )


def nsys_decode_profile_begin_forward_for_round(
    deps: DecodeRoundDeps, *, local_iteration: int, local_bsz: int, max_rank_bsz: int
) -> Optional[int]:
    return deps.obs._nsys_decode_profile_begin_forward(
        rank=deps.rank_ctx.rank,
        device=deps.torch_device,
        local_iteration=local_iteration,
        local_bsz=local_bsz,
        max_rank_bsz=max_rank_bsz,
    )


def nsys_decode_profile_end_forward_for_round(
    deps: DecodeRoundDeps, forward_idx: Optional[int]
) -> None:
    deps.obs._nsys_decode_profile_end_forward(
        forward_idx, rank=deps.rank_ctx.rank, device=deps.torch_device
    )


def sync_decode_moe_rank_counts_for_round(
    deps: DecodeRoundDeps, batch: List[int], *, reason: str
) -> int:
    return deps.rank_sync.sync_decode_moe_rank_counts(
        deps.phase_ctx, batch, reason=reason, decode_state=deps.decode_state
    )


def sync_decode_sequence_metadata(
    deps: DecodeRoundDeps, decode_uuids: List[str]
) -> None:
    deps.sync_seq_metadata_collective(
        decode_uuids,
        deps.global_batch,
        deps.seq_table.uuid_to_local,
        deps.traj_store,
        deps.rank_ctx.rank,
        deps.rank_ctx.world_size,
        decode_group_size=lambda: deps.rank_ctx.decode_group_size,
        sync_trajectory_metadata=deps.traj_store.sync_seq_metadata,
        owns_host_kv=deps.rank_ctx.owns_host_kv,
        collective=dist,
        owner_reports=deps.host_kv_owner_reports,
    )


# --------------------------------------------------------------------------
# KV capacity delegations (engine holds the kv_state single-writer owner)
# --------------------------------------------------------------------------


def wait_pending_kv_append_tasks(
    deps: DecodeRoundDeps,
    *,
    sync_distributed_errors: bool = False,
    defer_errors: bool = False,
    device_sync: bool = True,
    cohort_shutdown_probe: Optional[Callable[[], bool]] = None,
):
    """Return a drain outcome to shutdown-aware callers, otherwise a count."""
    outcome = deps.kv_engine._wait_pending_kv_append_tasks(
        deps.phase_ctx,
        sync_distributed_errors=sync_distributed_errors,
        defer_errors=defer_errors,
        device_sync=device_sync,
        async_dma=deps.async_dma,
        cohort_shutdown_probe=cohort_shutdown_probe,
    )
    if defer_errors and cohort_shutdown_probe is not None:
        return outcome
    return outcome.num_tasks


def ensure_host_kv_append_capacity(
    deps: DecodeRoundDeps, sequence_ids: List[int], sequence_lengths: List[int]
) -> None:
    deps.kv_engine._ensure_host_kv_append_capacity(
        deps.phase_ctx, sequence_ids, sequence_lengths
    )


def flush_deferred_kv_to_host(deps: DecodeRoundDeps) -> None:
    deps.kv_engine._flush_deferred_kv_to_host(
        deps.async_dma,
        _ensure_host_kv_append_capacity=functools.partial(
            ensure_host_kv_append_capacity, deps
        ),
    )


def host_capacity_due_all_ranks(deps: DecodeRoundDeps, batch: List[int]) -> bool:
    return deps.kv_engine._host_capacity_due_all_ranks(
        deps.phase_ctx,
        batch,
        _is_sequence_completed=functools.partial(is_sequence_completed_for_round, deps),
    )


def log_host_kv_health(deps: DecodeRoundDeps) -> None:
    deps.kv_engine._log_host_kv_health(node_id=deps.rank_ctx.node_id)


def put_sequences_on_hold(deps: DecodeRoundDeps, uuids: List[str]) -> None:
    deps.kv_engine._put_sequences_on_hold(
        deps.phase_ctx,
        uuids,
        _sync_sequence_metadata=functools.partial(sync_decode_sequence_metadata, deps),
    )


def finalize_async_load_minimal(
    deps: DecodeRoundDeps,
    async_task,
    pending_uuids: List[str],
    pending_local_indices: List[int],
    pending_global_ids: List[int],
    current_decode_uuids: List[str],
    current_batch: List[int],
    gpu_manager,
):
    updated_uuids, updated_batch = deps.kv_engine._finalize_async_load_minimal(
        deps.phase_ctx,
        async_task,
        pending_uuids,
        pending_local_indices,
        pending_global_ids,
        current_decode_uuids,
        current_batch,
        gpu_manager,
        deps.query_book,
        on_async_load_complete=deps.async_dma.clear_async_load_tensors,
    )
    # This returns a NEW ordered row list, so stamp it here rather than at
    # each caller: both the page-boundary planner and the decode loop call
    # this, and a caller that forgets would leave row-keyed state stale.
    deps.seq_table.bump_row_epoch()
    return updated_uuids, updated_batch


def integrate_pending_async_load(
    deps: DecodeRoundDeps,
    pending_async_task,
    pending_load_uuids: List[str],
    pending_load_local_indices: List[int],
    pending_load_global_ids: List[int],
    decode_uuids: List[str],
    batch: List[int],
    gpu_manager,
):
    return deps.kv_engine._integrate_pending_async_load(
        deps.phase_ctx,
        pending_async_task,
        pending_load_uuids,
        pending_load_local_indices,
        pending_load_global_ids,
        decode_uuids,
        batch,
        gpu_manager,
        _finalize_async_load_minimal=functools.partial(
            finalize_async_load_minimal, deps
        ),
    )


def rebuild_page_table_for_batch_for_round(
    deps: DecodeRoundDeps, batch: List[int], gpu_manager
) -> None:
    deps.kv_engine.rebuild_page_table_for_batch(
        batch,
        gpu_manager,
        rank=deps.rank_ctx.rank,
        global_batch=deps.global_batch,
        phase_state=deps.phase_state_mod,
        attn_wrapper=deps.attn_wrapper,
        seq_table=deps.seq_table,
    )


def install_decode_kv_append_callbacks_for_round(
    deps: DecodeRoundDeps, batch: List[int], batch_sequences: list
) -> None:
    deps.kv_engine.install_decode_kv_append_callbacks(
        batch,
        batch_sequences,
        kv_worker_view=getattr(deps.core_engine, "host_paged_kv_worker_view", None),
        aux_view=deps.kv_state.host_paged_kv_worker_view_aux,
        torch_device=deps.torch_device,
        sync_kv=BATCHGEN_SYNC_KV,
        phase_state=deps.phase_state_mod,
        attn_wrapper=deps.attn_wrapper,
        attn_wrapper_base=deps.attn_wrapper_base,
        aux_layers_with_slots=deps.kv_engine._aux_layers_with_slots,
        decode_phase_context_fn=lambda: deps.phase_ctx,
        ensure_async_dma=lambda: deps.async_dma,
    )


def page_boundary_fast_for_round(
    deps: DecodeRoundDeps,
    decode_uuids: List[str],
    batch: List[int],
    gpu_manager,
    pending_async_load_task,
    pending_load_uuids: List[str],
    pending_load_local_indices: List[int],
    pending_load_global_ids: List[int],
):
    """Dispatch one page boundary through the admission boundary executor."""
    outlet = deps.completion_outlet_factory()
    return deps.boundary_executor.page_boundary_fast(
        deps.phase_ctx,
        decode_uuids,
        batch,
        gpu_manager,
        pending_async_load_task,
        pending_load_uuids,
        pending_load_local_indices,
        pending_load_global_ids,
        timing=deps.boundary_timing_factory(),
        kv_engine=deps.kv_engine,
        decode_state=deps.decode_state,
        kv_state=deps.kv_state,
        async_dma=deps.async_dma,
        rank_sync=deps.rank_sync,
        phase_runtime=deps.phase_runtime,
        boundary_planner=deps.boundary_planner.BoundaryPlanner(),
        boundary_executor=deps.boundary_executor.BoundaryExecutor(),
        completion=deps.boundary_executor.CompletionIO(
            gather_completed_tokens=outlet.gather_completed_tokens,
            report_completion=outlet.report_completion,
        ),
        is_sequence_completed=functools.partial(is_sequence_completed_for_round, deps),
        query_book=deps.query_book,
        phase_state=deps.phase_state_mod,
        attn_wrapper=deps.attn_wrapper,
        enable_decode_preemption=deps.enable_decode_preemption,
        host_kv_watermark=deps.host_kv_watermark,
        require_decode_tokens_read=functools.partial(require_decode_tokens_read, deps),
        wait_pending_kv_append_tasks=functools.partial(
            wait_pending_kv_append_tasks, deps
        ),
        finalize_async_load_minimal=functools.partial(finalize_async_load_minimal, deps),
        rebuild_page_table_for_batch=functools.partial(
            rebuild_page_table_for_batch_for_round, deps
        ),
        sync_decode_moe_rank_counts=functools.partial(
            sync_decode_moe_rank_counts_for_round, deps
        ),
    )


# --------------------------------------------------------------------------
# Graph / model-state binders and readers
# --------------------------------------------------------------------------


def read_decode_step_graph(deps: DecodeRoundDeps):
    """The model-owned decode-graph step policy, or None.

    Declared accessor on the strategy manager (``decode_step_graph``):
    the decode driver reads it once per decode round and drives each
    step through ``begin_decode_step`` / ``replay_whole_model_step`` /
    ``end_decode_step``. A model without one decodes through the plain
    eager forward or the round-owned whole-model graph arms.
    """
    accessor = getattr(deps.parallel_manager, "decode_step_graph", None)
    return accessor() if accessor is not None else None


def decode_whole_model_segment_name(deps: DecodeRoundDeps) -> str:
    return deps.graph_runtime.whole_model_segment_name_or_default()


def assert_decode_step_within_graph_buckets(
    deps: DecodeRoundDeps, max_rank_bsz: int
) -> None:
    """Decode-step invariant on a whole-model graph deployment: the step's
    globally-synced max per-rank batch fits the top bucket. The top is the
    captured ladder's when a graph is live, else the derived ladder's.
    Admission is bounded by the decode width the ladder covers, so a wider
    step is a regression; every rank sees the same width and raises
    together. Eager deployments return without a check."""
    bucketing = deps.graph_runtime.whole_model_bucketing
    if (
        deps.graph_runtime.whole_model_graph
        and deps.graph_runtime.cuda_graph_manager is not None
        and bucketing is not None
    ):
        top = int(max(bucketing.bucket_sizes))
    elif deps.whole_model_graphs_requested and deps.decode_graph_bucket_sizes:
        top = int(max(deps.decode_graph_bucket_sizes))
    else:
        return
    if int(max_rank_bsz) <= top:
        return
    raise DecodeWidthExceedsGraphBucketError(
        f"Rank {deps.rank_ctx.rank}: decode step max per-rank batch "
        f"{int(max_rank_bsz)} exceeds the largest whole-model decode graph "
        f"bucket {top} while decode admission is bounded by the per-rank "
        "decode width (admission cap decode_padding_bsz="
        f"{deps.phase_runtime.decode_padding_bsz}); refusing to run the step "
        "eager. Raise --cuda-graph-max-bucket-size to at least "
        f"{int(max_rank_bsz)} and report the admission path that exceeded "
        "the decode width."
    )


def read_decode_max_seqlen(deps: DecodeRoundDeps) -> int:
    return int(deps.attn_wrapper_base.current_phase_state().max_seqlen or 0)


def read_decode_cache_seqlens(deps: DecodeRoundDeps):
    return deps.attn_wrapper_base.current_phase_state().cache_seqlens


def read_decode_position_ids(deps: DecodeRoundDeps):
    return deps.attn_wrapper_base.current_phase_state().position_ids


def read_decode_cur_batch(deps: DecodeRoundDeps):
    return tuple(deps.attn_wrapper_base.current_phase_state().cur_batch or ())


def read_decode_rank_counts(deps: DecodeRoundDeps):
    return (
        int(deps.decode_state.current_decode_local_batch_size),
        int(deps.decode_state.current_decode_max_rank_batch_size or 0),
        deps.decode_state.current_decode_rank_token_counts,
    )


def decode_profile_capture_state(deps: DecodeRoundDeps) -> DecodeProfileCapture:
    """One capture per worker generation; see batchgen.worker.decode_profile."""
    capture = deps.decode_state.decode_profile_capture
    if capture is None:
        capture = DecodeProfileCapture(
            deps.rank_ctx.rank,
            open_torch_decode_profiler,
            functools.partial(torch.cuda.synchronize, deps.torch_device),
        )
        deps.decode_state.update_metadata_staging(profile_capture=capture)
    return capture


def configure_decode_dispatch_trace_for_round(
    deps: DecodeRoundDeps, batch_sequences
) -> None:
    debug = deps.attn_wrapper_base.current_phase_state().batchgen_debug or {}
    deps.parallel_manager.configure_decode_dispatch_trace(
        debug, batch_sequences, deps.rank_ctx.rank
    )


def read_decode_step_model_metadata(
    deps: DecodeRoundDeps,
    global_decode_sequences,
    batch,
    probe_adapter,
    probe_round_request,
    probe_mismatch_logged,
) -> bool:
    deps.phase_state_mod.bind_debug(
        deps.attn_wrapper_base,
        batchgen_debug=deps.read_debug_values(),
    )
    bound_debug = deps.attn_wrapper_base.current_phase_state().batchgen_debug
    if (
        bound_debug is not None
        and probe_adapter is not None
        and not probe_mismatch_logged
    ):
        try:
            _step_probe_request = probe_adapter.criticality_probe_request(
                bound_debug, graph_enabled=True
            )
        except ValueError as _probe_exc:
            _step_probe_request = _probe_exc
        if _step_probe_request != probe_round_request:
            probe_mismatch_logged = True
            logging.warning(
                "Rank %s: [CRITICALITY_PROBE] a job admitted mid-round requests a "
                "different criticality probe (%s); this round keeps the request "
                "it was configured with until the next decode configure",
                deps.rank_ctx.rank,
                _step_probe_request,
            )
    decode_profile_capture_state(deps).step(bound_debug, len(batch))
    configure_decode_dispatch_trace_for_round(deps, global_decode_sequences)
    return probe_mismatch_logged


def teardown_decode_model_state(deps: DecodeRoundDeps) -> None:
    phase_state = deps.phase_state_mod
    phase_state.bind_kv_append(deps.attn_wrapper, kv_append_callback=None)
    phase_state.bind_decode_entry(
        deps.attn_wrapper,
        scale=None,
        past_key_states=None,
        gpu_paged_kv_manager=None,
        host_paged_kv_worker_view=None,
    )
    phase_state.bind_step(deps.attn_wrapper, cur_batch=None)

    # Also cleanup the base wrapper for models on the new wrapper system.
    phase_state.bind_decode_entry(
        deps.attn_wrapper_base,
        gpu_paged_kv_manager=None,
        gpu_paged_kv_manager_aux=None,
        host_paged_kv_worker_view=None,
        host_paged_kv_worker_view_aux=None,
    )
    phase_state.bind_step(
        deps.attn_wrapper_base,
        cache_seqlens=None,
        attention_mask=None,
        position_ids=None,
        max_seqlen=None,
        cur_batch=None,
    )
    # A profile window never outlives the decode round that opened it.
    decode_profile_capture_state(deps).end_round()
    deps.parallel_manager.flush_decode_dispatch_trace("decode_end", deps.rank_ctx.rank)
    phase_state.bind_debug(deps.attn_wrapper_base, batchgen_debug=None)
    phase_state.bind_kv_append(
        deps.attn_wrapper_base,
        kv_append_callback=None,
        kv_append_callback_aux=None,
    )
    deps.parallel_manager.on_decode_round_cleanup()


def eager_decode_model_forward(deps: DecodeRoundDeps, new_tokens: Any):
    """The default eager decode forward behind ``deps.decode_model_forward``."""
    state = deps.attn_wrapper_base.current_phase_state()
    adapter = deps.graph_runtime.cuda_graph_adapter
    if adapter is not None:
        return adapter.decode_eager_forward(
            deps.model,
            new_tokens,
            attention_mask=state.attention_mask,
            position_ids=state.position_ids,
        )
    return deps.model(
        new_tokens,
        attention_mask=state.attention_mask,
        position_ids=state.position_ids,
        use_cache=False,
    )


def _ensure_decode_metadata_capacity(deps: DecodeRoundDeps, batch_size: int) -> None:
    """Allocate reusable decode metadata buffers sized for the local batch."""
    current = deps.decode_state.decode_cache_seqlens_i32
    if current is not None and current.shape[0] >= batch_size:
        return

    capacity = max(1, batch_size)
    # Allocate OUTSIDE inference_mode so these persistent, reused buffers are
    # normal tensors. Otherwise, when this lazily (re)allocates inside the
    # decode loop's inference_mode, they become "inference tensors" and the
    # later configure-time bind (the graph-config metadata bind, called from
    # the orchestrator outside inference_mode on each new prefill wave)
    # fails with "Inplace update to inference tensor outside InferenceMode".
    with torch.inference_mode(False):
        seqlens_i32 = torch.empty(
            (capacity,), dtype=torch.int32, device=deps.torch_device
        )
        position_ids_i64 = torch.empty(
            (capacity, 1), dtype=torch.int64, device=deps.torch_device
        )
        seqlens_cpu_staging = torch.empty(
            (capacity,), dtype=torch.int32, pin_memory=True
        )
    deps.decode_state.update_metadata_staging(
        seqlens_cpu_staging=seqlens_cpu_staging,
        seqlens_i32=seqlens_i32,
        position_ids_i64=position_ids_i64,
    )
    deps.decode_state.decode_metadata_batch_key = None
    deps.decode_state.decode_metadata_cpu_seqlens = None


def bind_decode_attention_metadata_for_round(
    deps: DecodeRoundDeps,
    batch_sequences: List[SequenceEntry],
    cache_seqlens: List[int],
) -> Tuple[Any, Any]:
    _ensure_decode_metadata_capacity(deps, len(cache_seqlens))
    out = bind_decode_attention_metadata(
        batch_sequences,
        cache_seqlens,
        cache_seqlens_i32=deps.decode_state.decode_cache_seqlens_i32,
        position_ids_i64=deps.decode_state.decode_position_ids_i64,
        cache_seqlens_cpu_staging=deps.decode_state.decode_cache_seqlens_cpu_staging,
        prev_batch_key=deps.decode_state.decode_metadata_batch_key,
        prev_cpu_seqlens=deps.decode_state.decode_metadata_cpu_seqlens,
        staging_event=deps.decode_state.decode_metadata_staging_event,
        torch_device=deps.torch_device,
        deferred_readback=DECODE_DEFERRED_TOKEN_READBACK,
        torch_mod=torch,
    )
    deps.decode_state.update_metadata_staging(
        batch_key=out.batch_key,
        cpu_seqlens=out.cpu_seqlens,
        staging_event=out.staging_event,
    )
    return out.cache_view, out.position_view


def run_decoupled_gpu_decode(
    deps: DecodeRoundDeps,
    decode_uuids: List[str],
    batch: List[int],
    new_tokens: Any,
    past_key_states: Any = None,
    past_value_states: Any = None,
    scale_dict: Any = None,
) -> Tuple[List[str], List[int]]:
    """Execute one decoupled GPU decode round across all step stages.

    Mutates the single-writer owners on ``deps`` in place (cumulative
    counters and the readback latch on ``deps.decode_state``, boundary and
    deferred-KV state through the collaborating engines) and returns the
    terminal ``(decode_uuids, batch)`` row sets.
    """
    profile_capture = decode_profile_capture_state(deps)
    gpu_manager = deps.kv_state.gpu_paged_kv_cache_manager
    if gpu_manager is None:
        gpu_manager = getattr(deps.core_engine, "gpu_paged_kv_manager", None)

    worker_view = getattr(deps.core_engine, "host_paged_kv_worker_view", None)

    bind_decode_entry_model_state(
        deps,
        gpu_manager,
        worker_view,
        scale_dict,
        past_key_states,
        past_value_states,
        batch,
    )

    async_dma = deps.async_dma
    async_dma.reset_round()
    _prep_out = prepare_decode_round(
        batch=batch,
        local_to_uuid_map=deps.seq_table.local_to_uuid,
        sequences_with_gpu_kv=deps.kv_state.sequences_with_gpu_kv,
    )
    pending_async_task = _prep_out.pending_async_task
    pending_load_uuids = _prep_out.pending_load_uuids
    pending_load_local = _prep_out.pending_load_local
    pending_load_global = _prep_out.pending_load_global

    _dev_mem_query = (
        functools.partial(torch.cuda.mem_get_info, deps.torch_device)
        if torch.cuda.is_available()
        else None
    )

    _obs_out = initialize_decode_round_observability(
        rank=deps.rank_ctx.rank,
        batch=batch,
        global_batch=deps.global_batch,
        cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
        cumulative_decode_boundaries=deps.decode_state.cumulative_decode_boundaries,
        cumulative_boundary_ms=deps.decode_state.cumulative_boundary_ms,
        cumulative_forward_ms=deps.decode_state.cumulative_forward_ms,
        host_capacity_due_all_ranks=functools.partial(host_capacity_due_all_ranks, deps),
        sync_decode_moe_rank_counts=functools.partial(
            sync_decode_moe_rank_counts_for_round, deps
        ),
        model_parameters=deps.model.parameters,
        torch_device=deps.torch_device,
        device_memory_query=_dev_mem_query,
        step_counters=deps.decode_state.step_counters or None,
        probe=deps.graph_runtime.criticality_probe,
        probe_adapter=deps.graph_runtime.cuda_graph_adapter,
        probe_round_request=deps.graph_runtime.criticality_probe_request,
        read_decode_step_graph=functools.partial(read_decode_step_graph, deps),
    )
    publish_decode_round_obs(deps, _obs_out.step_counters)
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

    enable_decode_watchdog(deps)
    while decode_uuids:
        # --- Decode-step teardown boundary (top of step) ---
        if cohort_shutdown_requested(deps):
            handle_decode_cohort_shutdown(deps, pending_async_task)
            return decode_uuids, batch

        _sc_out = advance_decode_step_counts(
            local_iteration=local_iteration,
            cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
        )
        local_iteration = _sc_out.local_iteration
        deps.decode_state.cumulative_decode_iterations = (
            _sc_out.cumulative_decode_iterations
        )

        feed_watchdog(deps)
        feed_decode_watchdog(deps)

        _hb_out = record_decode_step_heartbeat(
            rank=deps.rank_ctx.rank,
            cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
            decode_uuids=decode_uuids,
            global_batch=deps.global_batch,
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
            warn_sampling_bad_rows=functools.partial(
                warn_sampling_bad_rows_for_round, deps
            ),
        )
        _hb_last_time = _hb_out.heartbeat_last_time
        _hb_tokens = _hb_out.heartbeat_tokens
        _step_split = _hb_out.step_split
        _bad_rows_drain_due = _hb_out.bad_rows_drain_due

        _hkv_out = record_host_kv_health(
            local_rank=deps.rank_ctx.local_rank,
            hkv_last_time=_hkv_last_time,
            log_host_kv_health=functools.partial(log_host_kv_health, deps),
        )
        _hkv_last_time = _hkv_out.hkv_last_time

        # Page boundary check
        if force_host_boundary or local_iteration - last_boundary >= deps.decision_interval:
            # [DEFERRED_READBACK_BOUNDARY_DRAIN]
            if _pending_step is not None:
                _finish = finish_deferred_decode_step(
                    deps, _pending_step, _readback_ring, overlapped=False
                )
                _pending_step = None
                if _finish != _DECODE_WAIT_COMPLETED:
                    handle_decode_cohort_shutdown(deps, pending_async_task)
                    return decode_uuids, batch
                if _bad_rows_drain_due:
                    _bad_rows_drain_due = False
                    warn_sampling_bad_rows_for_round(deps, _sampling_residency)
            last_boundary = local_iteration
            force_host_boundary = False

            (
                decode_uuids,
                batch,
                pending_async_task,
                pending_load_uuids,
                pending_load_local,
                pending_load_global,
                timing,
                watermark_triggered,
            ) = page_boundary_fast_for_round(
                deps,
                decode_uuids,
                batch,
                gpu_manager,
                pending_async_task,
                pending_load_uuids,
                pending_load_local,
                pending_load_global,
            )
            deps.seq_table.bump_row_epoch()

            deps.decode_state.cumulative_boundary_ms += timing.total_ms
            deps.decode_state.cumulative_decode_boundaries += 1

            _page_table_verified_this_batch = False

            _follow_up_out = verify_boundary_page_table(
                batch=batch,
                gpu_manager=gpu_manager,
                local_indices_to_global_seq_ids=functools.partial(
                    local_indices_to_global_seq_ids_for_round, deps
                ),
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
                rank=deps.rank_ctx.rank,
                global_batch_size=global_batch_size,
                admission_queue=deps.admission_queue,
                global_batch=deps.global_batch,
                host_kv_page_stats=deps.kv_state.host_kv_page_stats,
                cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
                cumulative_decode_boundaries=deps.decode_state.cumulative_decode_boundaries,
                wait_pending_kv_append_tasks=functools.partial(
                    wait_pending_kv_append_tasks, deps
                ),
                integrate_pending_async_load=functools.partial(
                    integrate_pending_async_load, deps
                ),
                put_sequences_on_hold=functools.partial(put_sequences_on_hold, deps),
                poll_admissions=deps.poll_admissions,
                rebuild_page_table_for_batch=functools.partial(
                    rebuild_page_table_for_batch_for_round, deps
                ),
                sync_decode_moe_rank_counts=functools.partial(
                    sync_decode_moe_rank_counts_for_round, deps
                ),
                rebuild_input_tokens=functools.partial(rebuild_input_tokens, deps),
                host_capacity_due_all_ranks=functools.partial(
                    host_capacity_due_all_ranks, deps
                ),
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
            rank=deps.rank_ctx.rank,
            batch=batch,
            decode_uuids=decode_uuids,
            global_batch=deps.global_batch if batch else None,
            local_to_uuid_map=deps.seq_table.local_to_uuid if batch else None,
            debug_sequences_for_decode_uuids=functools.partial(
                debug_sequences_for_decode_uuids, deps
            ),
            read_decode_step_model_metadata=functools.partial(
                read_decode_step_model_metadata, deps
            ),
            probe_adapter=_probe_adapter,
            probe_round_request=_probe_round_request,
            probe_mismatch_logged=_probe_mismatch_logged,
            decode_assert_enabled=deps.decode_assert_enabled,
        )
        batch_sequences = _step_prep.batch_sequences
        _probe_mismatch_logged = _step_prep.probe_mismatch_logged
        del _step_prep

        _split_t0 = time.perf_counter()
        _fwd_slot = _fwd_ring.begin(torch.cuda.current_stream(deps.torch_device))
        _probe_tag = None
        with torch.inference_mode():
            _replay_prep = prepare_decode_step_replay_metadata(
                rank=deps.rank_ctx.rank,
                decode_group_idx=deps.decode_state.decode_group_idx,
                local_iteration=local_iteration,
                batch=batch,
                batch_sequences=batch_sequences,
                new_tokens=new_tokens,
                page_table_verified_this_batch=_page_table_verified_this_batch,
                gpu_manager=gpu_manager,
                multi_batch_diag=deps.multi_batch_diag,
                rebind_decode_replay_model_metadata=functools.partial(
                    rebind_decode_replay_model_metadata, deps
                ),
            )
            new_tokens = _replay_prep.new_tokens
            _page_table_verified_this_batch = _replay_prep.page_table_verified_this_batch
            del _replay_prep

            _whole_model_graph_requested = deps.whole_model_graphs_requested
            (
                _cur_local_bsz,
                _cur_max_bsz,
                _cur_rank_counts,
            ) = read_decode_rank_counts(deps)
            _max_bs, _all_rank_counts, _rank_counts_synced = resolve_decode_step_rank_batch_size(
                batch=batch,
                whole_model_graph=deps.graph_runtime.whole_model_graph,
                whole_model_graph_requested=_whole_model_graph_requested,
                current_decode_rank_token_counts=_cur_rank_counts,
                current_decode_local_batch_size=_cur_local_bsz,
                current_decode_max_rank_batch_size=_cur_max_bsz,
                sync_decode_moe_rank_counts=functools.partial(
                    sync_decode_moe_rank_counts_for_round, deps
                ),
            )
            _, _cur_max_bsz, _live_rank_counts = read_decode_rank_counts(deps)
            if _rank_counts_synced:
                _all_rank_counts = _live_rank_counts

            _post_prep = prepare_decode_step_kv_and_profiling(
                rank=deps.rank_ctx.rank,
                local_iteration=local_iteration,
                cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
                batch=batch,
                batch_sequences=batch_sequences,
                gpu_manager=gpu_manager,
                graph_state=deps.graph_runtime,
                live_max_rank_bsz=_cur_max_bsz,
                live_rank_counts=_live_rank_counts,
                whole_model_graph_requested=_whole_model_graph_requested,
                install_decode_kv_append_callbacks=functools.partial(
                    install_decode_kv_append_callbacks_for_round, deps
                ),
                nsys_decode_profile_begin_forward=functools.partial(
                    nsys_decode_profile_begin_forward_for_round, deps
                ),
            )
            _nsys_forward_idx = _post_prep.nsys_forward_idx
            del _post_prep

            _fwd_out = execute_decode_step_forward_and_sample(
                rank=deps.rank_ctx.rank,
                batch=batch,
                batch_sequences=batch_sequences,
                new_tokens=new_tokens,
                max_bs=_max_bs,
                all_rank_counts=_all_rank_counts,
                local_iteration=local_iteration,
                nsys_forward_idx=_nsys_forward_idx,
                torch_device=deps.torch_device,
                gpu_manager=gpu_manager,
                graph_state=deps.graph_runtime,
                weight_passes=deps.weight_passes,
                decode_step_graph=_decode_step_graph,
                sampling_residency=_sampling_residency,
                probe=_probe,
                whole_model_graph_requested=_whole_model_graph_requested,
                assert_decode_step_within_graph_buckets=functools.partial(
                    assert_decode_step_within_graph_buckets, deps
                ),
                read_decode_max_seqlen=functools.partial(read_decode_max_seqlen, deps),
                read_decode_cache_seqlens=functools.partial(
                    read_decode_cache_seqlens, deps
                ),
                read_decode_position_ids=functools.partial(
                    read_decode_position_ids, deps
                ),
                read_decode_cur_batch=functools.partial(read_decode_cur_batch, deps),
                warn_decode_graph_span_exceeded=functools.partial(
                    warn_decode_graph_span_exceeded_for_round, deps
                ),
                decode_whole_model_segment_name=functools.partial(
                    decode_whole_model_segment_name, deps
                ),
                select_tokens=deps.select_decode_tokens,
                decode_model_forward=deps.decode_model_forward,
                nsys_decode_profile_end_forward=functools.partial(
                    nsys_decode_profile_end_forward_for_round, deps
                ),
            )
            new_tokens_out = _fwd_out.new_tokens
            _probe_tag = _fwd_out.probe_tag
            del _fwd_out

        new_tokens = new_tokens_out
        _split_t1 = time.perf_counter()
        _fwd_ring.end(_fwd_slot, torch.cuda.current_stream(deps.torch_device), tag=_probe_tag)

        _rb_out = complete_decode_step_readback(
            deferred_readback=_deferred_readback,
            new_tokens=new_tokens,
            batch=batch,
            batch_sequences=batch_sequences,
            local_iteration=local_iteration,
            forward_start=forward_start,
            split_t0=_split_t0,
            split_t1=_split_t1,
            torch_device=deps.torch_device,
            readback_ring=_readback_ring,
            pending_step=_pending_step,
            new_tokens_pinned=_new_tokens_pinned,
            new_tokens_ready=_new_tokens_ready,
            has_pending_kv_appends=async_dma.has_pending_kv_appends,
            step_split=_step_split,
            fwd_ring=_fwd_ring,
            probe=_probe,
            finish_deferred_decode_step=functools.partial(
                finish_deferred_decode_step, deps
            ),
            begin_deferred_decode_step=functools.partial(
                begin_deferred_decode_step, deps
            ),
            flush_deferred_kv_to_host=functools.partial(flush_deferred_kv_to_host, deps),
            wait_decode_tokens=functools.partial(wait_decode_tokens, deps),
            wait_pending_kv_append_tasks=functools.partial(
                wait_pending_kv_append_tasks, deps
            ),
            cohort_shutdown_requested=functools.partial(cohort_shutdown_requested, deps),
            is_sequence_completed=functools.partial(
                is_sequence_completed_for_round, deps
            ),
            append_trajectory_tokens=functools.partial(
                append_decode_trajectory_tokens, deps
            ),
            apply_decode_row_token=functools.partial(apply_decode_row_token, deps),
        )
        _pending_step = _rb_out.pending_step
        _new_tokens_pinned = _rb_out.new_tokens_pinned
        _rb_control = _rb_out.control
        _rb_ms_delta = _rb_out.forward_ms_delta
        del _rb_out
        if _rb_control == _READBACK_SHUTDOWN:
            handle_decode_cohort_shutdown(deps, pending_async_task)
            return decode_uuids, batch
        deps.decode_state.cumulative_forward_ms += _rb_ms_delta

    finish_decode_round(
        rank=deps.rank_ctx.rank,
        pending_step=_pending_step,
        wait_pending_kv_append_tasks=functools.partial(
            wait_pending_kv_append_tasks, deps
        ),
        pending_async_task=pending_async_task,
        on_async_load_complete=async_dma.clear_async_load_tensors,
        torch_device=deps.torch_device,
        step_counters=_step_counters,
        step_counters_interval_s=STEP_COUNTERS_INTERVAL_S,
        step_split=_step_split,
        fwd_ring=_fwd_ring,
        profile_capture=profile_capture,
        probe=_probe,
        teardown_decode_model_state=functools.partial(teardown_decode_model_state, deps),
        cumulative_decode_boundaries=deps.decode_state.cumulative_decode_boundaries,
        cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
        cumulative_forward_ms=deps.decode_state.cumulative_forward_ms,
        cumulative_boundary_ms=deps.decode_state.cumulative_boundary_ms,
        cb_debug=deps.cb_debug,
        decision_interval=deps.decision_interval,
        disable_decode_watchdog=functools.partial(disable_decode_watchdog, deps),
    )
    return decode_uuids, batch
