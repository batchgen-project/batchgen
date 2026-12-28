"""Responsibility: Run decode rounds, replay steps and dispatch page boundaries.
Owns: Step ordering and deferred token readback decisions.
Depends on: DecodeRoundDeps, completion predicates and readback helpers.
Out of scope: Construction of engines and ownership of KV pools.
"""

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
        "batchgen.sequence.lifespan",
        "batchgen.prefill.batch_order",
        "batchgen.sequence",
        "batchgen.profiling.timing",
        "batchgen.worker.admission.boundary_planner",
        "batchgen.worker.admission.context",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.completion",
        "batchgen.worker.server_config",
        "batchgen.worker.decode_profile",
        "batchgen.worker.decode_state",
        "batchgen.worker.deferred_readback",
        "batchgen.worker.gpu_residency",
        "batchgen.worker.graph_runtime",
        "batchgen.worker.indexing",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.phase_runtime",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.rank_context",
        "batchgen.worker.sampling_residency",
        "batchgen.worker.state.sequence_table",
        "batchgen.worker.step_timing",
        "batchgen.worker.admission.plan",
        "batchgen.worker.kda_lifecycle",
        "batchgen.worker.protocols",
        "batchgen.worker.sync",
        "batchgen.worker.state.trajectory_store",
        "batchgen.contracts.decode_step",
        "batchgen.worker.bounded_collective",
        "batchgen.worker.completion_delivery",
        "batchgen.worker.step_control_transport",
        "batchgen.worker.vanilla_stepper",
    ),
    "reads": (
        "async_dma.poll_retired_offloads",
        "batch_sequences[]._lifespan_log",
        "batch_sequences[].advance_tokens",
        "batch_sequences[].current_context_length",
        "batch_sequences[].decoded_length",
        "batch_sequences[].global_idx",
        "batch_sequences[].gpu_pages_allocated",
        "batch_sequences[].log_event",
        "batch_sequences[].original_prompt_length",
        "batch_sequences[].prompt_length",
        "batch_sequences[].repair_context_identity",
        "batch_sequences[].uuid",
        "decode_state.bind_step_channels",
        "decode_state.bind_step_scheduler",
        "decode_state.completion_delivery",
        "decode_state.batch_logprobs",
        "decode_state.logged_sampling",
        "decode_state.update_counters",
        "decode_step_graph.begin_decode_step",
        "decode_step_graph.end_decode_step",
        "decode_step_graph.replay_whole_model_step",
        "deps.admission_queue",
        "deps.async_dma",
        "deps.async_dma.has_pending_offload_slots",
        "deps.async_dma.poll_retired_offloads",
        "deps.async_dma.require_retired_offloads",
        "deps.async_dma.reset_round",
        "deps.attn_wrapper",
        "deps.attn_wrapper_base",
        "deps.attn_wrapper_base.current_phase_state",
        "deps.boundary_executor",
        "deps.boundary_planner",
        "deps.boundary_timing_factory",
        "deps.cb_debug",
        "deps.completion_ctx",
        "deps.completion_outlet",
        "deps.completion_outlet.gather_completed_tokens",
        "deps.completion_outlet.report_completion",
        "deps.core_engine",
        "deps.create_stepper",
        "deps.debug_values",
        "deps.decode_assert_enabled",
        "deps.decode_graph_bucket_sizes",
        "deps.decode_state",
        "deps.decode_state.current_decode_local_batch_size",
        "deps.decode_state.current_decode_max_rank_batch_size",
        "deps.decode_state.current_decode_rank_token_counts",
        "deps.decode_state.decode_cache_seqlens_i32.shape",
        "deps.decode_state.step_scheduler.executor",
        "deps.decode_state.step_scheduler.harvested",
        "deps.enable_decode_preemption",
        "deps.global_batch",
        "deps.global_batch.get_sequence",
        "deps.global_batch.get_sequence().uuid",
        "deps.global_batch.get_sequences_by_status",
        "deps.global_batch.has_queueing",
        "deps.graph_runtime",
        "deps.graph_runtime.compare_decode_outputs",
        "deps.graph_runtime.criticality_probe.begin_round",
        "deps.graph_runtime.cuda_graph_adapter",
        "deps.graph_runtime.cuda_graph_adapter.debug_options",
        "deps.graph_runtime.cuda_graph_adapter.decode_eager_forward",
        "deps.graph_runtime.cuda_graph_adapter.eligibility",
        "deps.graph_runtime.cuda_graph_adapter.on_decode_step_pre_forward",
        "deps.graph_runtime.cuda_graph_adapter.prepare_replay_inputs",
        "deps.graph_runtime.cuda_graph_adapter.stage_post_graph_kv",
        "deps.graph_runtime.cuda_graph_manager",
        "deps.graph_runtime.cuda_graph_manager.replay",
        "deps.graph_runtime.make_batch_state",
        "deps.graph_runtime.whole_model_bucketing.bucket_sizes",
        "deps.graph_runtime.whole_model_graph",
        "deps.host_kv_owner_reports",
        "deps.host_kv_watermark",
        "deps.kv_engine",
        "deps.kv_state",
        "deps.kv_state.sequences_with_gpu_kv.mark_resident",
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
        "deps.prefix_reuse",
        "deps.query_book",
        "deps.quiesce_decode",
        "deps.rank_ctx",
        "deps.rank_sync",
        "deps.repetition_ngram_check_interval",
        "deps.response_queue",
        "deps.scheduler_factory",
        "deps.self_exit",
        "deps.seq_table",
        "deps.seq_table.local_to_uuid.get",
        "deps.spec_settings",
        "deps.step_timeout",
        "deps.sync_seq_metadata_collective",
        "deps.torch_device",
        "deps.traj_store",
        "deps.traj_store.trajectory_book.last_generated_token",
        "deps.weight_passes",
        "deps.weight_passes.begin",
        "deps.weight_passes.end",
        "deps.whole_model_graphs_requested",
        "event.query",
        "forward_event_ring.take_summary",
        "fwd_ring.harvest",
        "fwd_ring.take_summary",
        "global_batch.composition_epoch",
        "global_batch.get_sequence",
        "global_batch.get_sequence().current_context_length",
        "global_batch.get_sequence().decoded_length",
        "global_batch.get_sequence().global_idx",
        "global_batch.get_sequence().gpu_pages_allocated",
        "global_batch.get_sequence().host_pages_allocated",
        "global_batch.get_sequence().prompt_length",
        "global_batch.get_sequences_by_status",
        "global_batch.has_evicted",
        "global_batch.has_queueing",
        "gpu_manager.auxiliary",
        "gpu_manager.free_page_count_fast",
        "gpu_manager.is_initialized",
        "gpu_manager.page_table_gpu_table",
        "gpu_manager.page_table_gpu_table.shape",
        "gpu_manager.page_table_slot_order",
        "gpu_manager.primary",
        "gpu_manager.rebuild_page_table",
        "index_req.global_batch",
        "index_req.global_batch.get_sequence",
        "index_req.global_batch.get_sequence().finish_and_release",
        "index_req.global_batch.get_sequence().had_initial_gpu_reservation",
        "index_req.global_batch.get_sequence().log_event",
        "index_req.global_batch.get_sequence().status",
        "index_req.global_batch.get_sequences_by_status",
        "index_req.local_to_uuid",
        "index_req.rank",
        "index_req.uuid_to_local",
        "kv_engine._get_effective_chunk_size",
        "kv_engine._put_sequences_on_hold",
        "kv_engine._release_gpu_kv_pages",
        "kv_engine._release_host_kv_pages_for_batch",
        "local_to_uuid_map.get",
        "marks.append",
        "model.parameters",
        "new_tokens.shape",
        "parallel_manager.on_decode_step_metadata",
        "pending_async_load_task.done",
        "pending_async_load_task.result",
        "pending_async_task.done",
        "pending_async_task.wait",
        "pending_step.local_iteration",
        "phase_runtime.server_layout",
        "phase_state.bind_step",
        "probe.before_replay",
        "probe.record",
        "probe.report",
        "probe_adapter.criticality_probe_request",
        "profile_capture.log_suffix",
        "rank_sync.self_exit_on_quiesce_deadline",
        "readback_ring.event",
        "rank_ctx.owns_host_kv",
        "rank_ctx.rank",
        "rank_sync._sync_completion_status_tensor",
        "rank_sync._sync_decode_uuids_tensor",
        "readback_ring.launch",
        "ring.abandon",
        "ring.event",
        "ring.read_tokens_and_counts",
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
        "seq_table.row_epoch",
        "sequences_with_gpu_kv.drop",
        "staging_event.query",
        "staging_event.record",
        "step.advanced",
        "step.batch_sequences",
        "step.batch_sequences[].advance_tokens",
        "step.batch_sequences[].decoded_length",
        "step.batch_sequences[].rebase_decoded_length",
        "step.batch_sequences[].uuid",
        "step.bs",
        "step.local_iteration",
        "step.row_active",
        "step.slot",
        "step_control.admission_ready",
        "step_control.flags",
        "step_counters.add_step",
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
        "transport.expected_load_holder_mask",
        "transport.load_holder_masks",
        "transport.name",
        "transport.process_group",
        "transport.stream",
        "transport.tp_group_ranks",
        "transport.world_size",
    ),
    "writes": (
        "cache_seqlens_cpu_staging[]",
        "seq._rep_count",
        "seq._rep_detected",
        "seq._rep_last_token",
        "seq.eos_reached",
        "step.accepted_counts",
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
    "writes_via_local": (),
    "mutates": (
        "marks.append()",
    ),
    "orderings": (
        "page-boundary wait for KV append and async loads precedes boundary planning, page-table rebuild, MoE rank-count sync, and the single closing dist.barrier().",
        "deferred decode readback waits on the previous step's CUDA event before consuming pinned token buffers and skips buffer reads when the wait is abandoned.",
        "decode forward replay/eager execution and sampling precede post-graph KV staging and KV-append callback submission.",
        "cumulative decode counters on deps.decode_state advance in step order: iterations at step entry, forward milliseconds after readback, boundary counters after each page boundary.",
    ),
}

import logging
import math
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Mapping, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.cuda_graph.buckets import DecodeWidthExceedsGraphBucketError
from batchgen.eventlog.counters import STEP_COUNTERS_INTERVAL_S, StepCounters
from batchgen.prefill.batch_order import local_indices_to_uuid_order
from batchgen.sequence import SequenceEntry, SequenceStatus, lifespan
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_gather_object,
    bounded_barrier,
    make_wait_probe,
)

if TYPE_CHECKING:
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.phase_runtime import PhaseRuntime
    from batchgen.worker.rank_context import RankContext
    from batchgen.worker.state.sequence_table import SequenceTable

from batchgen.worker import kda_lifecycle
from batchgen.worker.admission.context import DecodePhaseContext
from batchgen.worker.admission.plan import StatusEdge, update_batch_status
from batchgen.worker.completion import (
    CompletionContext,
    CompletionHandler,
    CompletionOutlet,
)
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
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.protocols import (
    DecodeRankSyncProtocol,
    DecodeWaveKVProtocol,
    KVPageBoundaryProtocol,
)
from batchgen.worker.sampling_residency import DecodeSamplingResidency
from batchgen.worker.sampling_residency import (
    select_tokens as _select_tokens_impl,
)
from batchgen.worker.server_config import (
    BATCHGEN_CB_DEBUG,
    BATCHGEN_MULTI_BATCH_DIAG,
)
from batchgen.worker.step_timing import (
    FORWARD_EVENT_RING_SLOTS,
    ForwardEventRing,
    format_decode_step_split,
    new_decode_step_split,
)
from batchgen.worker.sync import SyncContext

# ``_wait_decode_tokens``' two outcomes (single owner; the worker imports
# them).  COMPLETED is exactly what ``synchronize()`` guarantees: the step's
# device work is done and its readback buffers hold this step's tokens.
# ABANDONED means the cohort is being torn down and the event may never fire,
# so none of the step's outputs may be read.
_DECODE_WAIT_COMPLETED = "completed"
_DECODE_WAIT_ABANDONED = "abandoned"
# Optional decode-time invariant check: assert cache_seqlens <= gpu_pages_allocated * PAGE_SIZE.
BATCHGEN_DECODE_ASSERT = os.environ.get("BATCHGEN_DECODE_ASSERT", "0") == "1"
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
    deps: DecodeRoundDeps,
    *,
    decode_uuids,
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
) -> DecodeStepHeartbeatOutcome:
    rank = deps.rank_ctx.rank
    cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
    global_batch = deps.global_batch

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
            deps.obs._warn_sampling_bad_rows(sampling_residency)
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
    deps: DecodeRoundDeps,
    *,
    hkv_last_time,
) -> HostKVHealthLogOutcome:
    local_rank = deps.rank_ctx.local_rank

    # Host KV is shared per node, so local rank 0 of every node reports
    # its own regions; the audit walks the region under its locks, which
    # is why it rides this ~30 s cadence and never runs per step.
    if local_rank == 0 and time.perf_counter() - hkv_last_time >= 30.0:
        deps.kv_engine._log_host_kv_health(node_id=deps.rank_ctx.node_id)
        hkv_last_time = time.perf_counter()

    return HostKVHealthLogOutcome(hkv_last_time=hkv_last_time)


def finish_decode_round(
    deps: DecodeRoundDeps,
    *,
    pending_step,
    pending_async_task,
    step_counters,
    step_counters_interval_s,
    step_split,
    fwd_ring,
    profile_capture,
    probe,
    deadline_check=None, shutdown_probe=None,
) -> None:
    # Cleanup
    if pending_step is not None:
        # Every loop exit leaves through the page boundary, which drains
        # the deferred step; a step still pending here means an exit path
        # skipped that drain and its tokens would be lost.
        raise DeferredTokenReadbackError(
            f"Rank {deps.rank_ctx.rank}: decode loop exited with the sampled tokens of "
            f"local step {pending_step.local_iteration} still unread"
        )
    rank = deps.rank_ctx.rank
    on_async_load_complete = deps.async_dma.clear_async_load_tensors
    torch_device = deps.torch_device
    cumulative_decode_boundaries = deps.decode_state.cumulative_decode_boundaries
    cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
    cumulative_forward_ms = deps.decode_state.cumulative_forward_ms
    cumulative_boundary_ms = deps.decode_state.cumulative_boundary_ms
    cb_debug = deps.cb_debug

    drain_kwargs = (
        {
            "defer_errors": True,
            "deadline_check": deadline_check,
            "cohort_shutdown_probe": shutdown_probe,
        }
        if (deadline_check is not None or shutdown_probe is not None)
        else {}
    )
    outcome = wait_pending_kv_append_tasks(deps,
        sync_distributed_errors=True, **drain_kwargs
    )
    if drain_kwargs and outcome.aborted_for_shutdown:
        return
    if pending_async_task is not None:
        if deadline_check is not None or shutdown_probe is not None:
            if not callable(getattr(pending_async_task, "done", None)):
                raise ValueError("bounded async load wait requires task.done()")
            while not pending_async_task.done():
                if shutdown_probe is not None and shutdown_probe():
                    return
                if deadline_check is not None:
                    deadline_check("decode teardown async load")
                time.sleep(0.0005)
        if shutdown_probe is not None and shutdown_probe():
            return
        pending_async_task.wait()
    if shutdown_probe is not None and shutdown_probe():
        return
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

    teardown_decode_model_state(deps)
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
            f"{'='*50}"
        )

    deps.lifecycle.disable_decode_watchdog()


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
    deps: DecodeRoundDeps,
    *,
    batch: list[int],
) -> DecodeRoundPrepOutcome:
    local_to_uuid_map = deps.seq_table.local_to_uuid
    sequences_with_gpu_kv = deps.kv_state.sequences_with_gpu_kv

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
    global_batch_size: int
    force_host_boundary: bool
    max_batch_size: int
    cumulative_decode_iterations: int
    cumulative_decode_boundaries: int
    cumulative_boundary_ms: float
    cumulative_forward_ms: float
    page_table_verified_this_batch: bool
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
    deps: DecodeRoundDeps,
    *,
    batch,
    device_memory_query,
) -> DecodeRoundObservabilityOutcome:
    rank = deps.rank_ctx.rank
    global_batch = deps.global_batch
    cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
    cumulative_decode_boundaries = deps.decode_state.cumulative_decode_boundaries
    cumulative_boundary_ms = deps.decode_state.cumulative_boundary_ms
    cumulative_forward_ms = deps.decode_state.cumulative_forward_ms
    torch_device = deps.torch_device
    step_counters = deps.decode_state.step_counters or None
    probe = deps.graph_runtime.criticality_probe
    probe_adapter = deps.graph_runtime.cuda_graph_adapter
    probe_round_request = deps.graph_runtime.criticality_probe_request

    # Local iteration counter (for boundary interval tracking within this decode round)
    local_iteration = 0
    global_batch_size = len(global_batch)
    # Re-entry can be admitted with exactly enough host capacity for the
    # current context.  Force one planner pass before the first forward so
    # the next token never relies on an emergency append allocation.
    force_host_boundary = deps.kv_engine._host_capacity_due_all_ranks(
        deps.phase_ctx, batch,
        _is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq),
    )

    # ========== INITIAL MOE BUFFER SYNC ==========
    # Sync buffer size BEFORE first forward pass to prevent overflow.
    # Agree on the initial batch before the first step can reach a boundary.
    max_batch_size = deps.rank_sync.sync_decode_moe_rank_counts(
        deps.phase_ctx, batch, reason="decode_entry", decode_state=deps.decode_state
    )

    # OPTIMIZATION: Track if page table was verified since last batch change
    # Avoids redundant page table checks between boundaries
    _page_table_verified_this_batch = True  # Start True after entry check

    max_step_tokens = deps.phase_ctx.facts.max_step_tokens
    # Two alternating pinned slots retain the one launched-but-unread step.
    # Unit-width decoding has an implicit accepted count of one: it needs no
    # count allocation, fill or device-to-host count copy.
    _readback_ring = TokenReadbackRing(
        max(max_batch_size, 1),
        lambda n: torch.empty(n, max_step_tokens, dtype=torch.int64, pin_memory=True),
        torch.cuda.Event,
        max_step_tokens=max_step_tokens,
        count_buffer_factory=(
            (lambda n: torch.empty(n, dtype=torch.int32, pin_memory=True))
            if max_step_tokens > 1 else None
        ),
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
    _model_device = next(deps.model.parameters()).device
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
    _decode_step_graph = read_decode_step_graph(deps)

    return DecodeRoundObservabilityOutcome(
        local_iteration=local_iteration,
        global_batch_size=global_batch_size,
        force_host_boundary=force_host_boundary,
        max_batch_size=max_batch_size,
        cumulative_decode_iterations=cumulative_decode_iterations,
        cumulative_decode_boundaries=cumulative_decode_boundaries,
        cumulative_boundary_ms=cumulative_boundary_ms,
        cumulative_forward_ms=cumulative_forward_ms,
        page_table_verified_this_batch=_page_table_verified_this_batch,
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


def _drain_kv_append_tasks_bounded(
    wait_pending_kv_append_tasks, *, deadline_check, shutdown_probe,
) -> int:
    """Drain with caller-owned bounds while preserving the unprobed count API."""
    if deadline_check is not None or shutdown_probe is not None:
        outcome = wait_pending_kv_append_tasks(
            sync_distributed_errors=True,
            defer_errors=True,
            deadline_check=deadline_check,
            cohort_shutdown_probe=shutdown_probe,
        )
        if getattr(outcome, "aborted_for_shutdown", False):
            raise BoundedCollectiveShutdown("cohort shutdown during KV append drain")
        return int(outcome.num_tasks) if hasattr(outcome, "num_tasks") else int(outcome)
    return wait_pending_kv_append_tasks(sync_distributed_errors=True)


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
    indices: IndexLookupRequest,
    plan_boundary,
    apply_boundary_decisions,
    sync_decode_moe_rank_counts,
    advance_boundary_count,
    kv_engine: KVPageBoundaryProtocol,
    ctx: DecodePhaseContext,
    check_host_kv_watermark_trigger,
    timing,
    deadline_check=None,
    shutdown_probe=None,
) -> PageBoundaryOutcome:
    # Completion, eviction and load decisions read every row's stop state;
    # a deferred step's tokens must already be consumed on this rank.
    require_decode_tokens_read("_page_boundary_fast")
    probe = make_wait_probe(
        "page boundary", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
    )
    wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if probe is not None else {}
    boundary_start = time.perf_counter()

    # ========== PHASE 0: Wait for pending async operations ==========
    t0 = time.perf_counter()
    timing.num_kv_append_tasks = _drain_kv_append_tasks_bounded(
        wait_pending_kv_append_tasks,
        deadline_check=deadline_check,
        shutdown_probe=shutdown_probe,
    )
    timing.wait_kv_append_ms = (time.perf_counter() - t0) * 1000

    # Validate the entry UUID set before any conditional pending-load/empty
    # return.  Otherwise one rank can return while another enters the Phase 1
    # all-gather, deadlocking the process group.  This is deliberately a
    # cheap object gather at the boundary; the normal non-empty path performs
    # the full payload gather below as its next collective.
    t_sync = time.perf_counter()
    if world_size > 1:
        from batchgen.worker.sync import verify_decode_set_agreement

        verify_decode_set_agreement(
            dist,
            torch_device,
            rank,
            world_size,
            decode_uuids,
            probe=probe,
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
            if not pending_async_load_task.done():
                raise RuntimeError("load integration requires all holders to be ready")
            pending_async_load_task.result()

        timing.wait_async_load_ms = (time.perf_counter() - t0) * 1000

        # CPU Gloo barrier ensures all ranks finish async load before continuing
        # without touching CUDA stream 0.
        from batchgen.worker.sync import get_cpu_control_group

        _wa_barrier_group = get_cpu_control_group(world_size, dist_mod=dist)
        if probe is None:
            if _wa_barrier_group is not None:
                dist.barrier(group=_wa_barrier_group)
            else:
                dist.barrier()
        elif not bounded_barrier(
            device="cpu" if _wa_barrier_group is not None else torch_device,
            probe=probe,
            group=_wa_barrier_group,
        ):
            raise BoundedCollectiveShutdown("cohort shutdown during boundary load barrier")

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

        # Planning reads sequence allocations, not replay slots. Publish the
        # table once after growth, eviction and admission settle below.

    if not decode_uuids:
        timing.total_ms = (time.perf_counter() - boundary_start) * 1000
        return PageBoundaryOutcome(decode_uuids, batch, None, [], [], [], timing, False)

    decisions, global_seq_state, worker_view, chunk_size, t0 = plan_boundary(
        decode_uuids, gpu_manager, timing, t0, **wait_kwargs,
    )

    (
        decode_uuids, batch, new_async_task, new_load_uuids,
        new_load_local, new_load_global, no_decode_rows_left,
    ) = apply_boundary_decisions(
        decisions, decode_uuids, batch, gpu_manager, worker_view,
        global_seq_state, chunk_size, timing, boundary_start, t0, **wait_kwargs,
    )
    if no_decode_rows_left:
        return PageBoundaryOutcome(decode_uuids, batch, None, [], [], [], timing, False)

    # ========== FINAL PAGE TABLE REBUILD ==========
    t0 = time.perf_counter()
    if cb_debug:
        global_ids_for_rebuild = IndexManager.local_indices_to_global_seq_ids(indices, batch) if batch else []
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
    sync_decode_moe_rank_counts(batch, reason="page_boundary", **wait_kwargs)
    timing.moe_buffer_update_ms = (time.perf_counter() - t0) * 1000

    # ========== LAUNCH DEFERRED ASYNC LOAD (KV + KDA H2D DMA) ==========
    # Enqueue after r (rebuild_page_table) and moe (sync_decode_moe_rank_counts)
    # so tiny stream-0 metadata copies precede large h2d_stream_ transfers in
    # the GPU copy-engine FIFO; RecordProducerEvent() orders h2d_stream_ after
    # stream 0 while the CPU Gloo barrier below never syncs either CUDA stream.
    if (
        new_async_task is not None
        and getattr(type(new_async_task), "_is_deferred_async_load", False) is True
    ):
        new_async_task = new_async_task.launch()

    # ========== SINGLE FINAL BARRIER (CPU GLOO) ==========
    t0 = time.perf_counter()
    from batchgen.worker.sync import get_cpu_control_group

    _final_barrier_group = get_cpu_control_group(world_size, dist_mod=dist)
    if probe is None:
        if _final_barrier_group is not None:
            dist.barrier(group=_final_barrier_group)
        else:
            dist.barrier()
    elif not bounded_barrier(
        device="cpu" if _final_barrier_group is not None else torch_device,
        probe=probe,
        group=_final_barrier_group,
    ):
        raise BoundedCollectiveShutdown("cohort shutdown during final boundary barrier")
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
    expected_local = IndexManager.get_local_indices_for_uuids(indices, decode_uuids)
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
            chunk_val = kv_engine._get_effective_chunk_size(ctx)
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
    deps: DecodeRoundDeps,
    *,
    batch: list[int],
    gpu_manager: Any,
) -> BoundaryFollowUpOutcome:
    # Page table is already verified and rebuilt at the end of dispatch_page_boundary.
    return BoundaryFollowUpOutcome(page_table_verified_this_batch=True)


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
    deps: DecodeRoundDeps,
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
    global_batch_size: int,
    deadline_check=None, shutdown_probe=None,
) -> BoundaryDecisionOutcome:
    """Apply post-boundary decisions and return the updated loop state."""
    wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if deadline_check or shutdown_probe else {}
    rank = deps.rank_ctx.rank
    admission_queue = deps.admission_queue
    global_batch = deps.global_batch
    host_kv_page_stats = deps.kv_state.host_kv_page_stats
    cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
    cumulative_decode_boundaries = deps.decode_state.cumulative_decode_boundaries

    # Check if watermark triggered - interrupt decode for prefill
    if watermark_triggered:
        # CRITICAL FIX: Wait for pending KV append tasks BEFORE going ON_HOLD!
        # Without this, KV data may not be fully written to host when sequences
        # are later resumed, causing KV corruption and gibberish output.
        num_waited = _drain_kv_append_tasks_bounded(deps.async_dma.require_retired_offloads, deadline_check=deadline_check, shutdown_probe=shutdown_probe)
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
            decode_uuids, batch = deps.kv_engine._integrate_pending_async_load(
                deps.phase_ctx, pending_async_task, pending_load_uuids,
                pending_load_local, pending_load_global, decode_uuids, batch, gpu_manager,
                _finalize_async_load_minimal=lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs), **wait_kwargs,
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
        deps.kv_engine._put_sequences_on_hold(
            deps.phase_ctx, decode_uuids,
            _sync_sequence_metadata=lambda uuids, **kwargs: sync_decode_sequence_metadata(deps, uuids, **kwargs), **wait_kwargs,
        )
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
        admitted = deps.poll_admissions(**wait_kwargs)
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
            # Minimal log with compact boundary duration summary
            logging.info(
                f"[Decode {cumulative_decode_boundaries}] iter={cumulative_decode_iterations} | "
                f"STATUS: in_decode={num_in_decode}, onhold={num_onhold}, prefilled={num_prefilled}, "
                f"host_kv_total={num_host_kv_total}, completed={num_completed_total}/{global_batch_size}, "
                f"Δ completed={timing.num_completed}, loaded={timing.num_loaded}, onhold={timing.num_onhold}"
                f"{page_info} | boundary_ms={timing.total_ms:.1f} "
                f"(kv={timing.wait_kv_append_ms:.1f}, g={timing.gather_ms:.1f}, "
                f"p={timing.process_ms:.1f}, e={timing.extension_ms:.1f}, "
                f"r={timing.rebuild_ms:.1f}, b={timing.barrier_ms:.1f}, "
                f"wa={timing.wait_async_load_ms:.1f}, fin={timing.finalize_load_ms:.1f}, "
                f"la={timing.load_alloc_ms:.1f}, ll={timing.load_launch_ms:.1f}, "
                f"moe={timing.moe_buffer_update_ms:.1f})"
            )

    if not decode_uuids:
        # Check for pending loads
        if pending_load_uuids:
            decode_uuids, batch = deps.kv_engine._integrate_pending_async_load(
                deps.phase_ctx, pending_async_task, pending_load_uuids,
                pending_load_local, pending_load_global, decode_uuids, batch, gpu_manager,
                _finalize_async_load_minimal=lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs), **wait_kwargs,
            )
            deps.kv_engine.rebuild_page_table_for_batch(
                batch,
                gpu_manager,
                rank=deps.rank_ctx.rank,
                global_batch=deps.global_batch,
                phase_state=deps.phase_state_mod,
                attn_wrapper=deps.attn_wrapper,
                seq_table=deps.seq_table,
            )
            deps.rank_sync.sync_decode_moe_rank_counts(
                deps.phase_ctx, batch, reason="post_pending_load_finalize", decode_state=deps.decode_state, **wait_kwargs,
            )

            if batch:
                new_tokens = rebuild_input_tokens(deps, batch)

            pending_async_task = None
            pending_load_uuids = []
            pending_load_local = []
            pending_load_global = []

            if decode_uuids:
                force_host_boundary = deps.kv_engine._host_capacity_due_all_ranks(
                    deps.phase_ctx, batch,
                    _is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq), **wait_kwargs,
                )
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
    force_host_boundary = deps.kv_engine._host_capacity_due_all_ranks(
        deps.phase_ctx, batch,
        _is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq), **wait_kwargs,
    )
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

    new_tokens = rebuild_input_tokens(deps, batch)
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
    deps: DecodeRoundDeps,
    *,
    batch: List[int],
    decode_uuids: List[str],
    probe_adapter: Any,
    probe_round_request: Any,
    probe_mismatch_logged: bool,
) -> DecodeStepForwardMetadataOutcome:
    """Resolve per-step row lists, refresh step metadata, and check KV page bounds."""
    rank = deps.rank_ctx.rank
    global_batch = deps.global_batch if batch else None
    local_to_uuid_map = deps.seq_table.local_to_uuid if batch else None
    decode_assert_enabled = deps.decode_assert_enabled

    batch_sequences = (
        [global_batch.get_sequence(local_to_uuid_map[idx]) for idx in batch]
        if batch
        else []
    )
    global_decode_sequences = debug_sequences_for_decode_uuids(deps, decode_uuids)
    probe_mismatch_logged = read_decode_step_model_metadata(
        deps,
        global_decode_sequences,
        batch,
        probe_adapter,
        probe_round_request,
        probe_mismatch_logged,
    )
    if decode_assert_enabled and batch:
        for seq in batch_sequences:
            max_tokens = seq.gpu_pages_allocated * deps.phase_ctx.facts.page_size
            if seq.current_context_length > max_tokens:
                logging.error(
                    f"DECODE_ASSERT FAIL rank={rank}: {seq.uuid[:8]} gid={seq.global_idx} "
                    f"ctx={seq.current_context_length} > max_tokens={max_tokens} "
                    f"(pages={seq.gpu_pages_allocated}, PAGE_SIZE={deps.phase_ctx.facts.page_size}, "
                    f"prompt={seq.prompt_length}, orig_prompt={seq.original_prompt_length}, "
                    f"decoded={seq.decoded_length}, baseline={seq.reentry_decoded_baseline}, "
                    f"status={seq.status})"
                )
                raise RuntimeError(
                    f"cache_seqlens overrun: ctx={seq.current_context_length} > "
                    f"pages={seq.gpu_pages_allocated}×{deps.phase_ctx.facts.page_size}="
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
    deps: DecodeRoundDeps,
    *,
    local_iteration: int,
    batch: List[int],
    batch_sequences: list,
    new_tokens: Any,
    page_table_verified_this_batch: bool,
    gpu_manager: Any,
) -> DecodeStepReplayMetadataOutcome:
    """Validate context lengths, log multi-batch diagnostics, and rebind replay metadata."""
    rank = deps.rank_ctx.rank
    decode_group_idx = deps.decode_state.decode_group_idx
    multi_batch_diag = deps.multi_batch_diag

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
        deps,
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
    deps: DecodeRoundDeps,
    *,
    local_iteration: int,
    batch: List[int],
    batch_sequences: list,
    gpu_manager: Any,
    live_max_rank_bsz: int,
    live_rank_counts: Any,
    whole_model_graph_requested: bool,
) -> DecodeStepKvAndProfilingOutcome:
    """Install KV append callbacks, run adapter pre-forward diagnostics, and start forward profiling."""
    rank = deps.rank_ctx.rank
    cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
    graph_state = deps.graph_runtime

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
        owns_host_kv=deps.rank_ctx.owns_host_kv,
    )
    adapter = graph_state.cuda_graph_adapter
    if adapter is not None and deps.spec_settings is None:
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

    nsys_forward_idx = deps.obs._nsys_decode_profile_begin_forward(
        rank=rank, device=deps.torch_device,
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
    deps: DecodeRoundDeps,
    *,
    batch: List[int],
    batch_sequences: list,
    new_tokens: Any,
    max_bs: int,
    all_rank_counts: Any,
    local_iteration: int,
    nsys_forward_idx: Any,
    gpu_manager: Any,
    decode_step_graph: Any,
    sampling_residency: Any,
    probe: Any,
    whole_model_graph_requested: bool,
) -> DecodeStepForwardOutcome:
    """Execute one decode forward (adapter CUDA graph replay or eager), sampling, and KV staging."""
    rank = deps.rank_ctx.rank
    torch_device = deps.torch_device
    graph_state = deps.graph_runtime
    weight_passes = deps.weight_passes
    probe_tag = None
    assert_decode_step_within_graph_buckets(deps, max_bs)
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
        phase = deps.attn_wrapper_base.current_phase_state()
        adapter_batch_state = graph_state.make_batch_state(
            local_bsz=batch_size,
            max_rank_bsz=max_bs,
            rank_token_counts=all_rank_counts,
            cache_seqlens=phase.cache_seqlens,
            position_ids=phase.position_ids,
            max_seqlen=int(phase.max_seqlen or 0),
            cur_batch_sequence_ids=tuple(phase.cur_batch or ()),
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
            deps.obs._warn_decode_graph_span_exceeded(
                deps.phase_ctx, *adapter_decision.span_exceeded, graph_state=graph_state
            )
        elif adapter_decision.fail_on_eager:
            raise RuntimeError(
                "Whole-model CUDA graph was required but no replayable "
                "whole-model graph is available for this decode step "
                f"(bucket={adapter_decision.bucket}, reason={adapter_decision.reason})"
            )

    if use_graph:
        wm_seg_name = deps.graph_runtime.whole_model_segment_name_or_default()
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
            deps,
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
                step_logits = eager_decode_model_forward(deps, new_tokens).logits
        finally:
            if decode_step_graph is not None:
                decode_step_graph.end_decode_step()
        new_tokens_out = select_tokens(
            deps,
            step_logits[:, -1, :],
            batch_sequences,
            residency=sampling_residency,
            batch_rows=batch,
        )
        weight_passes.end()
    deps.obs._nsys_decode_profile_end_forward(
        nsys_forward_idx, rank=rank, device=torch_device
    )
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
    forward_ms_delta: float
    split_marks: tuple = ()


def complete_decode_step_readback(
    deps: DecodeRoundDeps,
    *,
    new_tokens: Any,
    batch: List[int],
    batch_sequences: list,
    local_iteration: int,
    forward_start: float,
    split_t0: float,
    split_t1: float,
    readback_ring: Any,
    pending_step: Any,
    step_split: Any,
    fwd_ring: Any,
    probe: Any,
    new_token_counts=None,
    record_decode_launch=None,
    seal_decode_offloads=None,
    deadline_check=None,
) -> DecodeStepReadbackOutcome:
    """Launch count-aware readback and reconcile through one shared consumer."""
    bs = new_tokens.shape[0]
    stream = torch.cuda.current_stream(deps.torch_device)
    if new_token_counts is None:
        rb_slot = readback_ring.launch(new_tokens, bs, stream)
    else:
        rb_slot = readback_ring.launch(new_tokens, bs, stream, counts=new_token_counts)
    if record_decode_launch is not None:
        record_decode_launch(readback_ring.event(rb_slot))
    split_t2 = time.perf_counter()
    rb_marks = [split_t2, split_t2, split_t2]
    if pending_step is not None:
        rb_marks = []
        wait_kwargs = {} if deadline_check is None else {"deadline_check": deadline_check}
        finish = finish_deferred_decode_step(
            deps, pending_step, readback_ring, overlapped=True, marks=rb_marks,
            **wait_kwargs,
        )
        pending_step = None
        if finish != _DECODE_WAIT_COMPLETED:
            return DecodeStepReadbackOutcome(
                control=_READBACK_SHUTDOWN, pending_step=None,
                forward_ms_delta=0.0,
            )
    deps.kv_engine._flush_deferred_kv_to_host(
        deps.async_dma,
        _ensure_host_kv_append_capacity=lambda ids, lengths: deps.kv_engine._ensure_host_kv_append_capacity(
            deps.phase_ctx, ids, lengths
        ),
    )
    if seal_decode_offloads is not None:
        seal_decode_offloads(local_iteration)
    deps.async_dma.poll_retired_offloads()
    split_kv = time.perf_counter()
    pending_step = begin_deferred_decode_step(
        deps, batch, batch_sequences, rb_slot, bs, local_iteration
    )
    split_end = time.perf_counter()
    split_marks = deferred_decode_step_marks(
        forward_start, split_t0, split_t1, split_t2,
        rb_marks[0], rb_marks[1], rb_marks[2], split_kv, split_end,
    )
    harvested = fwd_ring.harvest()
    if probe is not None:
        for tag, elapsed_ms in harvested:
            probe.record(tag, elapsed_ms)
    from batchgen.profiling.timing import get_decode_timer
    dt = get_decode_timer()
    if dt and dt.enabled:
        dt.log_summary()
        dt.reset()
    return DecodeStepReadbackOutcome(
        control=_READBACK_COMPLETED, pending_step=pending_step,
        forward_ms_delta=(split_end - forward_start) * 1000,
        split_marks=split_marks,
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
    sequences_with_gpu_kv: GpuResidencySet,
    prepare_decode_batch: Callable[[], List[str]],
    sync_ctx: SyncContext,
    rank_sync: DecodeRankSyncProtocol,
    index_req: IndexLookupRequest,
    kv_engine: DecodeWaveKVProtocol,
    decode_ctx: DecodePhaseContext,
    sync_sequence_metadata: Callable[[List[str]], None],
    gather_completed_tokens: Callable[[List[str]], Mapping[str, Any]],
    report_completion: Callable[..., None],
) -> List[str]:
    """Slot 14: select decode candidates, sync completions, release KV, and deliver."""
    rank = index_req.rank
    global_batch = index_req.global_batch
    decode_uuids = prepare_decode_batch()

    current_decoding = global_batch.get_sequences_by_status(SequenceStatus.IN_DECODE)
    seen = set(decode_uuids)
    for uuid in current_decoding:
        if uuid not in seen:
            decode_uuids.append(uuid)
            seen.add(uuid)

    decode_uuids.sort(key=lambda u: global_batch.get_sequence(u).global_idx)
    decode_uuids = rank_sync._sync_decode_uuids_tensor(
        sync_ctx, decode_uuids=decode_uuids
    )
    global_completed, decode_uuids = rank_sync._sync_completion_status_tensor(
        sync_ctx, decode_uuids=decode_uuids
    )

    if global_completed:
        sync_sequence_metadata(list(global_completed))
        gathered_texts = gather_completed_tokens(list(global_completed))
        completed_list = list(global_completed)
        my_completed = [u for u in completed_list if u in index_req.uuid_to_local]
        if my_completed:
            gpu_allocated = [u for u in my_completed if u in sequences_with_gpu_kv]
            if gpu_allocated:
                kv_engine._release_gpu_kv_pages(
                    decode_ctx, IndexManager.get_local_indices_for_uuids(index_req, gpu_allocated)
                )
            kv_engine._release_host_kv_pages_for_batch(
                decode_ctx, my_completed,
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
    kda_restore_s: float = 0.0
    kda_bytes: int = 0
    host_kv_load_s: float = 0.0
    host_kv_bytes: int = 0


def configure_decode_wave_local_rows_and_graphs(
    *,
    deps: DecodeRoundDeps,
    decode_uuids: List[str],
    index_req: IndexLookupRequest,
    args: Any,
    model_context_length: int,
    sync_sequence_metadata: Callable[[List[str]], None],
    assign_decode_dp_groups: Callable[[List[str]], None],
    adopt_debug_state: Callable[[str], None],
    debug_values: Callable[[], Any],
    bind_decode_attention_metadata_for_graph_config: Callable[[List[int]], None],
    prewarm_decode_jit: Callable[[], None],
    decode_graph_capture_needed_at_configure: Callable[[bool], bool],
    warmup_cuda_graphs: Callable[[], None],
) -> DecodeWaveConfigOutcome:
    """Slot 15: bind local decode rows, configure decode metadata, and warm graphs."""
    if decode_uuids:
        sync_sequence_metadata(decode_uuids)

    assign_decode_dp_groups(decode_uuids)
    rank = deps.rank_ctx.rank
    global_batch = deps.global_batch
    deps.seq_table.check_binding_matches_group(
        decode_uuids, "decode entry", rank_ctx=deps.rank_ctx, get_sequence=global_batch.get_sequence
    )
    kda_start = time.perf_counter()
    restored = kda_lifecycle.restore_wave_decode_states(
        deps.traj_store, deps.seq_table, global_batch, decode_uuids,
        rank_ctx=deps.rank_ctx, kv_state=deps.kv_state, prefix_reuse=deps.prefix_reuse,
        core_engine=deps.core_engine, model_context_length=model_context_length,
        parallel_manager=deps.parallel_manager,
    )
    kda_restore_s = time.perf_counter() - kda_start
    kda_store = getattr(deps.traj_store, "kda_record_store", None)
    kda_bytes = (
        len(restored)
        * (int(kda_store.unit_count) // max(1, int(deps.rank_ctx.decode_group_size)))
        * int(kda_store.unit_layout.total_bytes)
        if restored and kda_store is not None
        else 0
    )
    local_decode_indices = IndexManager.get_local_indices_for_uuids(index_req, decode_uuids)
    global_decode_sequences = debug_sequences_for_decode_uuids(deps, decode_uuids)
    adopt_debug_state("decode")
    deps.phase_state_mod.bind_debug(deps.attn_wrapper_base, batchgen_debug=debug_values())
    configure_decode_dispatch_trace_for_round(deps, global_decode_sequences)

    load = {"host_kv_load": 0.0, "host_kv_bytes": 0}
    config_start = time.perf_counter()
    deps.kv_engine.config_decoding_for_batch(
        decode_uuids, local_decode_indices, ctx=deps.phase_ctx,
        live_phase_key=deps.phase_runtime.live_phase_key, parallel_manager=deps.parallel_manager,
        global_batch=global_batch, rank=rank, world_size=deps.rank_ctx.world_size,
        torch_device=deps.torch_device, model=deps.model,
        gpu_paged_kv_cache_manager=deps.kv_state.gpu_paged_kv_cache_manager,
        local_to_uuid_map=index_req.local_to_uuid,
        sequences_with_gpu_kv=deps.kv_state.sequences_with_gpu_kv, cb_debug=deps.cb_debug,
        load_metrics=load,
    )
    deps.rank_sync.sync_decode_moe_rank_counts(
        deps.phase_ctx, local_decode_indices, reason="pre_decode_warmup", decode_state=deps.decode_state
    )
    bind_decode_attention_metadata_for_graph_config(local_decode_indices)
    config_elapsed_s = time.perf_counter() - config_start
    update_batch_status(global_batch, rank, decode_uuids, SequenceStatus.IN_DECODE, StatusEdge.DECODE_ENTRY)
    sync_sequence_metadata(decode_uuids)

    prewarm_decode_jit()
    deps.graph_runtime.configure_criticality_probe(debug_values(), args=args, rank=rank)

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
        kda_restore_s=kda_restore_s,
        kda_bytes=kda_bytes,
        host_kv_load_s=float(load["host_kv_load"]),
        host_kv_bytes=int(load["host_kv_bytes"]),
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
    finish_decode_interval: Callable[..., None],
    poll_admissions: Callable[..., Any],
    check_host_kv_watermark_trigger: Callable[..., bool],
    kv_engine: DecodeWaveKVProtocol,
    decode_ctx: DecodePhaseContext,
    sync_sequence_metadata: Callable[..., None],
    torch_device=None,
    deadline_check=None,
    shutdown_probe=None,
    disable_decode_watchdog=None,
) -> DecodeWaveExitOutcome:
    """Slot 16: finish decode interval, poll admissions, and break for prefill if triggered."""
    probe = make_wait_probe(
        "finalize decode wave interval", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
    )
    wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if probe is not None else {}
    try:
        if probe is not None and probe():
            raise BoundedCollectiveShutdown("cohort shutdown before decode wave interval cleanup")
        if wait_kwargs:
            finish_decode_interval(**wait_kwargs)
        else:
            finish_decode_interval()
        if probe is not None and probe():
            raise BoundedCollectiveShutdown("cohort shutdown after finish_decode_interval")
        if probe is None:
            dist.barrier()
        elif not bounded_barrier(device=torch_device or "cpu", probe=probe):
            raise BoundedCollectiveShutdown("cohort shutdown during decode wave finalize barrier")

        if admission_queue is not None:
            admitted = poll_admissions(**wait_kwargs)
            if admitted and rank == 0:
                logging.info(f"[DECODE] Mid-cycle admission, total in batch: {len(global_batch)}")

        has_pending = global_batch.has_queueing() or (
            enable_host_kv_eviction and global_batch.has_evicted()
        )
        needs_prefill = has_pending and check_host_kv_watermark_trigger(**wait_kwargs)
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
                kv_engine._put_sequences_on_hold(
                    decode_ctx, in_decode_uuids, _sync_sequence_metadata=sync_sequence_metadata, **wait_kwargs
                )
            return DecodeWaveExitOutcome(break_for_prefill=True)

        return DecodeWaveExitOutcome(break_for_prefill=False)
    finally:
        if disable_decode_watchdog is not None:
            disable_decode_watchdog()


def resolve_decode_step_rank_batch_size(deps: DecodeRoundDeps, *, batch: List[int]):
    state = deps.decode_state
    current_decode_rank_token_counts = state.current_decode_rank_token_counts
    current_decode_local_batch_size = state.current_decode_local_batch_size
    current_decode_max_rank_batch_size = state.current_decode_max_rank_batch_size
    max_step_tokens = deps.phase_ctx.facts.max_step_tokens
    all_rank_counts = current_decode_rank_token_counts
    if (all_rank_counts is None or current_decode_local_batch_size != len(batch)
            or current_decode_max_rank_batch_size < len(batch)):
        raise RuntimeError("decode membership changed without coordinated rank-count agreement")
    max_bs = max(current_decode_max_rank_batch_size, 1)
    if max_step_tokens < 1:
        raise ValueError("max_step_tokens must be positive")
    if isinstance(all_rank_counts, torch.Tensor):
        # Rank masks stay on device; iterating/int()-casting them would add D2H.
        if max_step_tokens != 1:
            all_rank_counts = all_rank_counts * max_step_tokens
    else:
        if any(type(rows) is not int or rows < 0 for rows in all_rank_counts):
            raise ValueError("host rank counts must be nonnegative integers")
        all_rank_counts = tuple(rows * max_step_tokens for rows in all_rank_counts)
    return max_bs * max_step_tokens, all_rank_counts, False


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
        if staging_event is not None and not staging_event.query():
            raise RuntimeError("decode metadata staging buffer still in use")
        for i, value in enumerate(cache_seqlens_key):
            cache_seqlens_cpu_staging[i] = value
        cache_view.copy_(cache_seqlens_cpu_staging[:batch_size], non_blocking=True)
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
    phase_state.bind_decode_entry(
        attn_wrapper,
        gpu_paged_kv_manager=gpu_manager,
        host_paged_kv_worker_view=worker_view,
        scale=scale_dict,
        past_key_states=past_key_states,
    )
    phase_state.bind_step(
        attn_wrapper,
        cur_batch=local_indices_to_global_seq_ids_for_round(deps, batch) if batch else [],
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
    if batch:
        phase_state.bind_step(
            attn_wrapper,
            attention_mask=None,
        )
        (
            decode_cache_seqlens_view,
            decode_position_ids_view,
        ) = bind_decode_attention_metadata_for_round(deps, batch_sequences, cache_seqlens)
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
            new_tokens = rebuild_input_tokens(deps, batch)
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
        deps.decode_state.invalidate_metadata_cache()

    if batch:
        phase_state.bind_step(
            attn_wrapper,
            cur_batch=local_indices_to_global_seq_ids_for_round(deps, batch),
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

    The orchestrator snapshots dependencies for each decode round.
    Each internal decode stage takes ``deps`` and
    reaches state through its single-writer owners (``decode_state``,
    ``kv_state``, ``graph_runtime``, ``phase_runtime``, ``seq_table``,
    ``traj_store``, ``prefix_reuse``, ``async_dma``) and collaborating
    engines — never through a worker reference.
    """

    # Immutable rank/config facts & composition-root handles
    rank_ctx: Any
    torch_device: Any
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
    phase_ctx: DecodePhaseContext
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
    completion_ctx: CompletionContext
    completion_outlet: CompletionOutlet
    # Process-wide wrapper seam (injected for CPU unit testability)
    phase_state_mod: Any
    attn_wrapper: Any
    attn_wrapper_base: Any
    poll_admissions: Callable[[], Any]
    debug_values: Optional[dict]
    repetition_ngram_check_interval: int = 64
    spec_settings: Any = None
    step_timeout: Optional[float] = None
    response_queue: Any = None
    scheduler_factory: Any = None
    create_stepper: Any = None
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


def local_indices_to_global_seq_ids_for_round(
    deps: DecodeRoundDeps, local_indices: List[int]
) -> List[int]:
    request = IndexLookupRequest(
        rank=deps.rank_ctx.rank,
        local_to_uuid=deps.seq_table.local_to_uuid,
        uuid_to_local=deps.seq_table.uuid_to_local,
        global_batch=deps.global_batch,
    )
    return IndexManager.local_indices_to_global_seq_ids(request, local_indices)


def debug_sequences_for_decode_uuids(deps: DecodeRoundDeps, decode_uuids) -> list:
    if deps.global_batch is None:
        return []
    sequences = []
    for uuid in decode_uuids or []:
        seq = deps.global_batch.get_sequence(uuid)
        if seq is not None:
            sequences.append(seq)
    return sequences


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
    if CompletionHandler.should_stop_at_eos(
        deps.completion_ctx, token_id, getattr(seq, "ignore_eos", False)
    ):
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
        if not seq._rep_detected and seq.decoded_length >= 6 and seq.decoded_length % deps.repetition_ngram_check_interval == 0:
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

    The last launched decode step's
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


def wait_decode_tokens(deps, event, *, deadline_check=None) -> str:
    """Poll the readback event, including during cohort shutdown."""
    probe = deps.rank_sync._cohort_shutdown_probe_value
    if event.query():
        return _DECODE_WAIT_COMPLETED
    if probe is not None and probe():
        return _DECODE_WAIT_ABANDONED
    spin_until = time.perf_counter() + _DECODE_EVENT_SPIN_BUDGET_S
    while True:
        if event.query():
            return _DECODE_WAIT_COMPLETED
        if deadline_check is not None:
            deadline_check("decode token readback")
        if time.perf_counter() >= spin_until:
            break
    while True:
        if probe is not None and probe():
            return _DECODE_WAIT_ABANDONED
        if event.query():
            return _DECODE_WAIT_COMPLETED
        if deadline_check is not None:
            deadline_check("decode token readback")
        time.sleep(_DECODE_EVENT_POLL_INTERVAL_S)


def begin_deferred_decode_step(
    deps,
    batch: List[int],
    batch_sequences: List[SequenceEntry],
    slot: int,
    bs: int,
    local_iteration: int,
) -> PendingDecodeStep:
    """Capture row ownership; only vanilla has a known unit advance."""
    row_active = [not CompletionHandler.is_sequence_completed(deps.completion_ctx, seq) for seq in batch_sequences]
    advanced = deps.phase_ctx.facts.max_step_tokens == 1
    if advanced:
        for seq, live in zip(batch_sequences, row_active):
            if live:
                seq.advance_tokens(1)
    deps.decode_state.update_batch_sizing(tokens_unread=1)
    return PendingDecodeStep(
        slot=slot, bs=bs, batch=list(batch),
        batch_sequences=list(batch_sequences), row_active=row_active,
        local_iteration=local_iteration, advanced=advanced,
    )


def consume_deferred_decode_tokens(
    deps, step: PendingDecodeStep, token_ids, counts=None,
) -> None:
    """Clamp and reconcile retired token chains in sequential token order."""
    if len(token_ids) != len(step.batch_sequences):
        raise RuntimeError("decode readback rows do not match the launched batch")
    if counts is None:
        counts = [1] * len(token_ids)
        token_ids = [[token] for token in token_ids]
    if len(counts) != len(token_ids):
        raise ValueError("readback count rows do not match tokens")
    control = deps.decode_state.step_scheduler
    executor = None if control is None else control.executor
    clamped = []
    for seq, live, tokens, raw in zip(step.batch_sequences, step.row_active, token_ids, counts):
        if live and step.advanced:
            # Undo the known vanilla forecast before applying the shared clamp.
            seq.rebase_decoded_length(seq.decoded_length - 1)
        count, _, _ = CompletionHandler.clamp_accepted_tokens_for_sequence(
            deps.completion_ctx, seq, tokens, raw,
        )
        clamped.append(count if live else 0)
    bind_logprobs = getattr(executor, "bind_retired_logprobs", None)
    if bind_logprobs is not None:
        bind_logprobs(step.local_iteration, step.batch_sequences, clamped)
    accepted = [0] * len(step.batch_sequences)
    for column in range(max(clamped, default=0)):
        rows = [i for i, seq in enumerate(step.batch_sequences)
            if column < clamped[i] and not CompletionHandler.is_sequence_completed(deps.completion_ctx, seq)]
        append_decode_trajectory_tokens(deps,
            [step.batch_sequences[i] for i in rows],
            [token_ids[i][column] for i in rows],
        )
        for i in rows:
            seq = step.batch_sequences[i]
            seq.advance_tokens(1)
            accepted[i] += 1
            apply_decode_row_token(deps, seq, token_ids[i][column], i, step.local_iteration)
    if deps.decode_state.batch_logprobs:
        for i, seq in enumerate(step.batch_sequences):
            history = deps.decode_state.batch_logprobs.get(seq.uuid)
            if history is not None and deps.rank_ctx.owns_host_kv(seq):
                start = seq.decoded_length - accepted[i]
                for col in range(accepted[i], clamped[i]):
                    history.pending.pop(start + col, None)
    step.accepted_counts = tuple(accepted)
    control = deps.decode_state.step_scheduler
    if control is not None:
        retire_tokens = getattr(executor, "retire_tokens", None)
        if retire_tokens is not None:
            retire_tokens(step.local_iteration, token_ids, accepted, raw_counts=counts)
        control.harvested(step.local_iteration, accepted,
            [CompletionHandler.is_sequence_completed(deps.completion_ctx, seq) for seq in step.batch_sequences])


def finish_deferred_decode_step(
    deps,
    step: PendingDecodeStep,
    ring: TokenReadbackRing,
    *,
    overlapped: bool,
    marks: Optional[List[float]] = None,
    deadline_check=None,
) -> str:
    """Read a retired slot; KV completion is polled independently.

    Only teardown waits for DMA. The caller guarantees the readback event
    has retired before entering this consumer during steady decode.
    """
    status = wait_decode_tokens(deps, ring.event(step.slot), deadline_check=deadline_check)
    if marks is not None:
        marks.append(time.perf_counter())
    if status == _DECODE_WAIT_ABANDONED:
        ring.abandon(step.slot)
        return _DECODE_WAIT_ABANDONED
    if deps.rank_sync._cohort_shutdown_requested():
        ring.abandon(step.slot)
        return _DECODE_WAIT_ABANDONED
    deps.async_dma.poll_retired_offloads()
    if marks is not None:
        marks.append(time.perf_counter())
    if deps.rank_sync._cohort_shutdown_requested():
        ring.abandon(step.slot)
        return _DECODE_WAIT_ABANDONED
    token_ids, counts = ring.read_tokens_and_counts(step.slot, step.bs)
    consume_deferred_decode_tokens(deps, step, token_ids, counts)
    deps.decode_state.update_batch_sizing(tokens_unread=0)
    if marks is not None:
        marks.append(time.perf_counter())
    return _DECODE_WAIT_COMPLETED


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


def record_step_transport_probes(decode_state, *, rank_sync, rank, self_exit):
    """The compute-stream event does not cover control votes or boundary gathers."""
    from types import SimpleNamespace

    probes = []
    try:
        for name in ("control_transport", "boundary_transport"):
            transport = getattr(decode_state, name, None)
            if transport is not None and transport.stream is not None:
                event = torch.cuda.Event()
                event.record(transport.stream)
                probes.append(SimpleNamespace(done=event.query))
    except Exception as exc:
        diagnostics = (f"Rank {rank}: cannot record control transport quiesce: {exc}",)
        self_exit(rank_sync.self_exit_on_quiesce_deadline(rank=rank, diagnostics=diagnostics))
        return None
    return tuple(probes)


def reset_quiesced_step_channels(decode_state, device):
    """Discard pending votes only after all streams retired. Reuse groups and streams."""
    from batchgen.worker.step_control_transport import (
        create_step_control_transport,
    )

    def reset(transport):
        if transport is None:
            return None
        kwargs = {}
        if transport.stream is not None:
            kwargs = dict(process_group=transport.process_group, side_stream=transport.stream, device=device)
        elif getattr(transport, "process_group", None) is not None:
            kwargs = dict(process_group=transport.process_group)
        return create_step_control_transport(
            transport.name, world_size=transport.world_size,
            tp_group_ranks=transport.tp_group_ranks,
            expected_load_holder_mask=transport.expected_load_holder_mask,
            load_holder_masks=transport.load_holder_masks, **kwargs,
        )

    control = getattr(decode_state, "control_transport", None)
    boundary = getattr(decode_state, "boundary_transport", None)
    if control is not None or boundary is not None:
        decode_state.bind_step_channels(reset(control), reset(boundary), decode_state.completion_delivery)
    if getattr(decode_state, "step_scheduler", None) is not None:
        decode_state.bind_step_scheduler(None)


def handle_decode_cohort_shutdown(
    deps: DecodeRoundDeps, pending_async_task
) -> None:
    """Mark the shutdown observed and quiesce local in-flight decode work."""
    deps.rank_sync.mark_cohort_shutdown_observed()
    probes = record_step_transport_probes(
        deps.decode_state, rank_sync=deps.rank_sync, rank=deps.rank_ctx.rank, self_exit=deps.self_exit,
    )
    if probes is None:
        return
    effective_async_task = (
        pending_async_task
        if pending_async_task is not None
        else deps.async_dma.pending_async_load_task
    )
    outcome = deps.quiesce_decode(
        deps.rank_sync,
        rank=deps.rank_ctx.rank,
        torch_device=deps.torch_device,
        pending_kv_append_tasks=deps.async_dma.pending_kv_append_tasks + deps.async_dma.pending_offload_tasks + probes,
        pending_async_task=effective_async_task,
        wait_pending_kv_append_tasks=lambda **kwargs: wait_pending_kv_append_tasks(deps, **kwargs),
        disable_decode_watchdog=deps.lifecycle.disable_decode_watchdog,
        take_deferred_wait_errors=deps.async_dma.take_deferred_wait_errors,
        poll_retired_offloads=deps.async_dma.poll_retired_offloads,
        on_async_load_drained=deps.async_dma.clear_async_load_tensors,
    )
    if outcome.self_exit_required:
        deps.self_exit(
            deps.rank_sync.self_exit_on_quiesce_deadline(
                rank=deps.rank_ctx.rank, diagnostics=outcome.diagnostics
            )
        )
        return
    reset_quiesced_step_channels(deps.decode_state, deps.torch_device)


def publish_decode_round_obs(deps: DecodeRoundDeps, step_counters) -> None:
    deps.decode_state.update_batch_sizing(tokens_unread=0)
    deps.decode_state.publish_step_counters(step_counters)


def sync_decode_sequence_metadata(
    deps: DecodeRoundDeps, decode_uuids: List[str], **wait_hooks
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
        owner_reports=deps.host_kv_owner_reports, device=deps.torch_device, **wait_hooks,
    )


# --------------------------------------------------------------------------
# KV capacity delegations (engine holds the kv_state single-writer owner)
# --------------------------------------------------------------------------


def wait_pending_kv_append_tasks(
    deps: DecodeRoundDeps,
    *,
    deadline_check=None,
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
        async_dma=deps.async_dma, deadline_check=deadline_check,
        cohort_shutdown_probe=cohort_shutdown_probe,
    )
    if defer_errors and (cohort_shutdown_probe is not None or deadline_check is not None):
        return outcome
    return outcome.num_tasks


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


def decode_profile_capture_state(deps: DecodeRoundDeps) -> DecodeProfileCapture:
    """One capture per worker generation; see batchgen.worker.decode_profile."""
    capture = deps.decode_state.decode_profile_capture
    if capture is None:
        capture = DecodeProfileCapture(
            deps.rank_ctx.rank,
            open_torch_decode_profiler,
            lambda device=deps.torch_device: torch.cuda.synchronize(device),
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
        batchgen_debug=deps.debug_values,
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


def _build_sampling_tensors_for_model(model, batch_sequences: list) -> tuple:
    if not batch_sequences or not any(getattr(seq, "sampling_params", None) is not None for seq in batch_sequences):
        return None, None, None
    device = next(model.parameters()).device
    from batchgen.worker.sampling_residency import resolve_sampling_values
    temperatures, probabilities, limits = resolve_sampling_values(batch_sequences)
    temps = torch.tensor(temperatures, dtype=torch.float32, device=device)
    top_ps = torch.tensor(probabilities, dtype=torch.float32, device=device)
    top_ks = torch.tensor(limits, dtype=torch.int64, device=device)
    return temps, top_ps, top_ks


def _batch_all_greedy(batch_sequences: list) -> bool:
    from batchgen.worker.sampling_residency import (
        batch_all_greedy,
        resolve_sampling_values,
    )
    return batch_all_greedy(resolve_sampling_values(batch_sequences)[0])


def select_batch_tokens(
    logits: torch.Tensor, batch_sequences: Optional[list] = None, residency=None, batch_rows: Optional[list] = None,
    *, attn_tp_size: int, model, rank_ctx: RankContext, phase_runtime: PhaseRuntime, parallel_manager,
    decode_state: DecodeRuntimeState, global_batch, seq_table: SequenceTable, completion_ctx: CompletionContext,
    verify: bool = False,
) -> torch.Tensor:
    """Select tokens for prefill or decode and update the shared sampling log latch."""
    def completed(seq) -> bool:
        return CompletionHandler.is_sequence_completed(completion_ctx, seq)

    def build_tensors(sequences: list) -> tuple:
        return _build_sampling_tensors_for_model(model, sequences)

    selected, logged = _select_tokens_impl(
        logits, batch_sequences, residency=residency, batch_rows=batch_rows, attn_tp_size=attn_tp_size,
        rank=rank_ctx.rank, server_layout=phase_runtime.server_layout, parallel_manager=parallel_manager,
        batch_logprobs=decode_state.batch_logprobs, owns_host_kv=rank_ctx.owns_host_kv,
        is_sequence_completed=completed, decode_batch_all_greedy=_batch_all_greedy,
        build_sampling_tensors=build_tensors, logged_sampling=decode_state.logged_sampling,
        membership_epoch=global_batch.composition_epoch if residency is not None else None,
        row_epoch=seq_table.row_epoch if residency is not None else None,
        verify=verify,
    )
    if logged:
        decode_state.update_counters(logged_sampling=True)
    return selected


def select_tokens(deps: DecodeRoundDeps, logits, batch_sequences, *, residency, batch_rows):
    """Sample a decode step using the current phase layout and row identity."""
    return select_batch_tokens(
        logits, batch_sequences, residency=residency, batch_rows=batch_rows,
        attn_tp_size=deps.phase_runtime.server_layout.decode.attention.group_size,
        model=deps.model, rank_ctx=deps.rank_ctx, phase_runtime=deps.phase_runtime,
        parallel_manager=deps.parallel_manager, decode_state=deps.decode_state,
        global_batch=deps.global_batch, seq_table=deps.seq_table,
        completion_ctx=deps.completion_ctx, verify=deps.decode_assert_enabled,
    )


def eager_decode_model_forward(deps: DecodeRoundDeps, new_tokens: Any):
    """Run eager decode with the current attention metadata."""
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
    deps.decode_state.invalidate_metadata_cache()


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
        torch_mod=torch,
    )
    deps.decode_state.update_metadata_staging(
        batch_key=out.batch_key,
        cpu_seqlens=out.cpu_seqlens,
        staging_event=out.staging_event,
    )
    return out.cache_view, out.position_view


def make_step_wait_deadline(deps, step_id: int):
    """Share one monotonic budget across all waits for this step/boundary."""
    from threading import Thread

    timeout = deps.step_timeout
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("decode_step_timeout must be a finite positive number")
    start = last_warning = time.monotonic()
    rank = deps.rank_ctx.rank
    warn_thread = None

    def _emit_stall_warning(rank, elapsed, phase, step_id):
        try:
            logging.warning(
                "Rank %s: waiting %.1fs for %s at decode step %s",
                rank, elapsed, phase, step_id,
            )
        except BaseException:
            # Diagnostics must never disable deadline or shutdown polling.
            pass

    def check(phase):
        nonlocal last_warning, warn_thread
        now = time.monotonic()
        elapsed = now - start
        if timeout is not None and elapsed > timeout:
            raise TimeoutError(
                f"Rank {rank}: {phase} timed out after "
                f"{elapsed:.1f}s at decode step {step_id} "
                f"(decode_step_timeout={timeout}s)"
            )
        if now - last_warning > 5.0:
            last_warning = now
            if warn_thread is None or not warn_thread.is_alive():
                try:
                    candidate = Thread(
                        target=_emit_stall_warning,
                        args=(rank, elapsed, phase, step_id),
                        daemon=True,
                    )
                    candidate.start()
                    warn_thread = candidate
                    # Preserve immediate logs on healthy sinks, but bound a wedged one.
                    warn_thread.join(timeout=0.05)
                except BaseException:
                    # Diagnostics must never break deadline polling (e.g. thread exhaustion).
                    pass

    # Keep stall warnings and the serving wait-hook contract when disabled.
    return check


def collect_step_control_flags(
    deps, step_control, async_dma, gpu_manager, sequences,
    pending_load_uuids, pending_async_task, force_host_boundary,
):
    """Snapshot host-side control state at the point a step vote is submitted."""
    from batchgen.contracts.decode_step import StepActionFlags

    async_dma.poll_retired_offloads()
    max_rank_bsz = int(getattr(deps.phase_runtime, "decode_padding_bsz", 0) or 0) or None
    kda_mgr_fn = getattr(deps.traj_store, "kda_state_manager", None)
    kda_mgr = kda_mgr_fn() if callable(kda_mgr_fn) else None
    free_state_slots = (
        int(kda_mgr.get_stats().num_free_state_items)
        if kda_mgr is not None
        else None
    )
    admission_ready = step_control.admission_ready(
        deps.global_batch,
        deps.seq_table.uuid_to_local,
        gpu_manager.free_page_count_fast(),
        max_rank_bsz=max_rank_bsz,
        pending_load_count=len(pending_load_uuids),
        free_state_slots=free_state_slots,
    )
    intake_ready = bool(deps.rank_ctx.rank == 0 and deps.admission_queue is not None
        and not deps.admission_queue.empty())
    watermark_due = False
    if deps.enable_decode_preemption and deps.rank_ctx.local_rank == 0 and (
        deps.global_batch.has_queueing() or (
            deps.phase_ctx.facts.enable_host_kv_eviction and deps.global_batch.has_evicted()
        )
    ):
        host_stats = deps.kv_engine._credit_reclaimable_prefix_pages(deps.phase_ctx, deps.kv_engine._get_host_kv_utilization(deps.phase_ctx))
        watermark_due = host_stats["free_percent"] > deps.host_kv_watermark

    flags = step_control.flags(
        sequences=sequences,
        pending_load=bool(pending_load_uuids) and (
            pending_async_task is None or pending_async_task.done()),
        admission=admission_ready,
        interrupt=intake_ready or watermark_due,
    )
    if force_host_boundary:
        flags |= StepActionFlags.ANY_HOST_GROWTH_DUE
    return flags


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
        deps,
        batch=batch,
    )
    pending_async_task = _prep_out.pending_async_task
    pending_load_uuids = _prep_out.pending_load_uuids
    pending_load_local = _prep_out.pending_load_local
    pending_load_global = _prep_out.pending_load_global

    _dev_mem_query = (
        (lambda: torch.cuda.mem_get_info(deps.torch_device))
        if torch.cuda.is_available()
        else None
    )

    _obs_out = initialize_decode_round_observability(
        deps,
        batch=batch,
        device_memory_query=_dev_mem_query,
    )
    publish_decode_round_obs(deps, _obs_out.step_counters)
    local_iteration = _obs_out.local_iteration
    global_batch_size = _obs_out.global_batch_size
    force_host_boundary = _obs_out.force_host_boundary
    _page_table_verified_this_batch = _obs_out.page_table_verified_this_batch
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

    deps.lifecycle.enable_decode_watchdog()
    from batchgen.contracts.decode_step import STEP_BOUNDARY_ACTIONS
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel
    from batchgen.worker.step_control_transport import (
        create_step_control_transport,
    )
    from batchgen.worker.step_timing import DecodeStepTimer
    from batchgen.worker.vanilla_stepper import DecodeForwardInputs
    if deps.decode_state.control_transport is None:
        _tp_size = deps.phase_ctx.facts.attn_tp_size
        # Per-step control votes overlap with Stream-0 CUDA graphs and NVLS/NCCL
        # collectives; use async CPU Gloo so voting never contends with GPU SMs
        # or NCCL communicators. Boundary transport also uses CPU Gloo on
        # non-speculative paths to avoid pinning an idle NCCL communicator in HBM,
        # reserving side_stream_nccl only when speculative decoding borrows it.
        control = create_step_control_transport(
            "local" if deps.rank_ctx.world_size == 1 else "gloo",
            world_size=deps.rank_ctx.world_size,
            tp_group_ranks=tuple(tuple(range(i, i + _tp_size))
                for i in range(0, deps.rank_ctx.world_size, _tp_size)),
        )
        _boundary_backend = (
            "local"
            if deps.rank_ctx.world_size == 1
            else ("side_stream_nccl" if deps.spec_settings is not None else "gloo")
        )
        boundary = create_step_control_transport(
            _boundary_backend,
            world_size=deps.rank_ctx.world_size,
            **({"device": deps.torch_device} if _boundary_backend == "side_stream_nccl" else {}),
        )
        delivery = CompletionDeliveryChannel(
            rank=deps.rank_ctx.rank, world_size=deps.rank_ctx.world_size, response_queue=deps.response_queue,
        )
        deps.decode_state.bind_step_channels(control, boundary, delivery)
    _forward_inputs = DecodeForwardInputs()
    _executor = deps.create_stepper(boundary_transport=deps.decode_state.boundary_transport,
        forward_inputs=_forward_inputs, gpu_manager=gpu_manager, async_dma=async_dma,
    )
    step_control = deps.scheduler_factory(
        transport=deps.decode_state.control_transport, async_dma=async_dma,
        page_size=deps.phase_ctx.facts.page_size, max_step_tokens=deps.phase_ctx.facts.max_step_tokens,
        crossing_reserve_pages=deps.phase_ctx.facts.crossing_reserve_pages,
        draft_kv_pages_per_seq=deps.phase_ctx.facts.draft_kv_pages_per_seq,
        boundary_transport=deps.decode_state.boundary_transport, completions=deps.decode_state.completion_delivery,
        executor=_executor,
    )
    deps.decode_state.bind_step_scheduler(step_control)
    from batchgen.worker.bounded_collective import BoundaryGatherShutdown
    try:
        # Membership is fixed until the next bind. Keep references to the
        # live entries so votes still observe retired tokens and completions.
        _control_sequences = [deps.global_batch.get_sequence(deps.seq_table.local_to_uuid[i]) for i in batch]
        step_control.bind(
            _control_sequences,
            model_context_length=deps.completion_ctx.model_context_length,
            deadline_check=make_step_wait_deadline(deps, deps.decode_state.cumulative_decode_iterations),
            shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
        )
    except BoundaryGatherShutdown:
        handle_decode_cohort_shutdown(deps, pending_async_task)
        return decode_uuids, batch

    # Every rank participates in the same per-step control sequence.
    _pending_vote_step_id = None
    while decode_uuids:
        _step_timer = DecodeStepTimer()
        # --- Decode-step teardown boundary (top of step) ---
        if deps.rank_sync._cohort_shutdown_requested():
            handle_decode_cohort_shutdown(deps, pending_async_task)
            _step_timer.finish(_step_split)
            return decode_uuids, batch

        _sc_out = advance_decode_step_counts(
            local_iteration=local_iteration,
            cumulative_decode_iterations=deps.decode_state.cumulative_decode_iterations,
        )
        local_iteration = _sc_out.local_iteration
        deps.decode_state.set_cumulative_iterations(_sc_out.cumulative_decode_iterations)

        # Feed watchdogs to prevent timeout during long decoding
        deps.lifecycle.feed_watchdog()
        deps.lifecycle.feed_decode_watchdog()

        # Step counters: field bumps and one time compare per step; the
        # event payload is built only when its interval has elapsed.
        _hb_out = record_decode_step_heartbeat(deps,
            decode_uuids=decode_uuids,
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
        )
        _hb_last_time = _hb_out.heartbeat_last_time
        _hb_tokens = _hb_out.heartbeat_tokens
        _step_split = _hb_out.step_split
        _bad_rows_drain_due = _hb_out.bad_rows_drain_due

        _hkv_out = record_host_kv_health(deps,
            hkv_last_time=_hkv_last_time,
        )
        _hkv_last_time = _hkv_out.hkv_last_time

        _step_timer.mark("loop")
        _check_step_wait_deadline = make_step_wait_deadline(deps, deps.decode_state.cumulative_decode_iterations)

        if _pending_step is not None and getattr(_executor, "retire_before_launch", False):
            _retired = finish_deferred_decode_step(deps,
                _pending_step, _readback_ring, overlapped=True,
                deadline_check=_check_step_wait_deadline,
            )
            _pending_step = None
            if _retired != _DECODE_WAIT_COMPLETED:
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch

        _step_timer.mark("bookkeeping")
        # Every rank votes for this exact step, including ranks with no rows.
        if _pending_vote_step_id is None:
            _flags = collect_step_control_flags(deps,
                step_control, async_dma, gpu_manager, _control_sequences,
                pending_load_uuids, pending_async_task, force_host_boundary,
            )
            step_control.vote(deps.decode_state.cumulative_decode_iterations, _flags)
        elif _pending_vote_step_id != deps.decode_state.cumulative_decode_iterations:
            raise RuntimeError(
                f"pending control vote step {_pending_vote_step_id} does not match "
                f"decode step {deps.decode_state.cumulative_decode_iterations}"
            )
        _step_timer.mark("scheduler")
        _resolution = step_control.poll_commit()
        while _resolution is None:
            if deps.rank_sync._cohort_shutdown_requested():
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch
            _check_step_wait_deadline("step control poll_commit")
            async_dma.poll_retired_offloads()
            _resolution = step_control.poll_commit()
        _pending_vote_step_id = None
        step_control.apply(_resolution)
        _step_timer.mark("control")
        if step_control.exchange_completions(
            _resolution, deadline_check=_check_step_wait_deadline,
            shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
        ) is False:
            handle_decode_cohort_shutdown(deps, pending_async_task)
            _step_timer.finish(_step_split)
            return decode_uuids, batch
        _step_timer.mark("completion")
        if _resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS:
            # [DEFERRED_READBACK_BOUNDARY_DRAIN]
            if _pending_step is not None:
                _finish = finish_deferred_decode_step(deps,
                    _pending_step, _readback_ring, overlapped=False,
                    deadline_check=_check_step_wait_deadline,
                )
                _pending_step = None
                if _finish != _DECODE_WAIT_COMPLETED:
                    handle_decode_cohort_shutdown(deps, pending_async_task)
                    _step_timer.finish(_step_split)
                    return decode_uuids, batch
                if _bad_rows_drain_due:
                    _bad_rows_drain_due = False
                    deps.obs._warn_sampling_bad_rows(_sampling_residency)
            _step_timer.mark("bookkeeping")
            step_control.deliver(deps.decode_state.cumulative_decode_iterations, _control_sequences, deps.completion_outlet)
            _step_timer.mark("completion")
            # Membership may change only after both native copy pools retire.
            while async_dma.has_pending_offload_slots() or (
                pending_async_task is not None and not pending_async_task.done()
            ):
                if deps.rank_sync._cohort_shutdown_requested():
                    handle_decode_cohort_shutdown(deps, pending_async_task)
                    _step_timer.finish(_step_split)
                    return decode_uuids, batch
                _check_step_wait_deadline("boundary DMA drain")
                async_dma.poll_retired_offloads()
            step_control.begin_boundary_fence(deps.decode_state.cumulative_decode_iterations, pending_async_task)
            while not step_control.poll_boundary_fence(deps.decode_state.cumulative_decode_iterations):
                if deps.rank_sync._cohort_shutdown_requested():
                    handle_decode_cohort_shutdown(deps, pending_async_task)
                    _step_timer.finish(_step_split)
                    return decode_uuids, batch
                _check_step_wait_deadline("boundary fence poll")
            _step_timer.mark("boundary")
            if step_control.flush_completions(
                deadline_check=_check_step_wait_deadline,
                shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
            ) is False:
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch
            _step_timer.mark("completion")
            async_dma.require_retired_offloads()
            force_host_boundary = False

            from batchgen.worker.bounded_collective import (
                BoundedCollectiveShutdown,
            )
            try:
                outlet = deps.completion_outlet
                (
                    decode_uuids,
                    batch,
                    pending_async_task,
                    pending_load_uuids,
                    pending_load_local,
                    pending_load_global,
                    timing,
                    watermark_triggered,
                ) = deps.boundary_executor.page_boundary_fast(
                    deps.phase_ctx,
                    decode_uuids,
                    batch,
                    gpu_manager,
                    pending_async_task,
                    pending_load_uuids,
                    pending_load_local,
                    pending_load_global,
                    timing=deps.boundary_timing_factory(),
                    deadline_check=_check_step_wait_deadline, shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
                    dispatch_page_boundary=dispatch_page_boundary,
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
                    is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq),
                    query_book=deps.query_book,
                    phase_state=deps.phase_state_mod,
                    attn_wrapper=deps.attn_wrapper,
                    enable_decode_preemption=deps.enable_decode_preemption,
                    host_kv_watermark=deps.host_kv_watermark,
                    require_decode_tokens_read=lambda where: require_decode_tokens_read(deps, where),
                    wait_pending_kv_append_tasks=deps.async_dma.require_retired_offloads,
                    finalize_async_load_minimal=lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs),
                )
            except BoundedCollectiveShutdown:
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch
            deps.seq_table.bump_row_epoch()

            deps.decode_state.record_boundary_timing(timing.total_ms)

            # Batch may have changed - need to verify page table
            _page_table_verified_this_batch = False

            _follow_up_out = verify_boundary_page_table(deps,
                batch=batch,
                gpu_manager=gpu_manager,
            )
            _page_table_verified_this_batch = _follow_up_out.page_table_verified_this_batch

            try:
                _decision = decide_after_page_boundary(deps,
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
                    global_batch_size=global_batch_size,
                    deadline_check=_check_step_wait_deadline,
                    shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
                )
            except BoundedCollectiveShutdown:
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch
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
            _step_timer.mark("boundary")
            if _control == _BOUNDARY_BREAK:
                _step_timer.finish(_step_split)
                break
            from batchgen.worker.bounded_collective import (
                BoundaryGatherShutdown,
            )
            try:
                _control_sequences = [deps.global_batch.get_sequence(deps.seq_table.local_to_uuid[i]) for i in batch]
                step_control.bind(
                    _control_sequences,
                    model_context_length=deps.completion_ctx.model_context_length,
                    deadline_check=_check_step_wait_deadline,
                    shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
                )
            except BoundaryGatherShutdown:
                handle_decode_cohort_shutdown(deps, pending_async_task)
                _step_timer.finish(_step_split)
                return decode_uuids, batch
            if _control == _BOUNDARY_CONTINUE:
                _step_timer.finish(_step_split)
                continue

        _step_timer.mark("loop")
        _step_plan = step_control.plan(deps.decode_state.cumulative_decode_iterations)
        _step_timer.mark("scheduler")
        # Forward pass
        forward_start = time.perf_counter()

        _step_prep = prepare_decode_step_forward_metadata(deps,
            batch=batch,
            decode_uuids=decode_uuids,
            probe_adapter=_probe_adapter,
            probe_round_request=_probe_round_request,
            probe_mismatch_logged=_probe_mismatch_logged,
        )
        batch_sequences = _step_prep.batch_sequences
        _probe_mismatch_logged = _step_prep.probe_mismatch_logged
        del _step_prep

        _split_t0 = time.perf_counter()
        _fwd_slot = _fwd_ring.begin(torch.cuda.current_stream(deps.torch_device))
        _probe_tag = None
        with torch.inference_mode():
            _replay_prep = prepare_decode_step_replay_metadata(deps,
                local_iteration=local_iteration,
                batch=batch,
                batch_sequences=batch_sequences,
                new_tokens=new_tokens,
                page_table_verified_this_batch=_page_table_verified_this_batch,
                gpu_manager=gpu_manager,
            )
            new_tokens = _replay_prep.new_tokens
            _page_table_verified_this_batch = _replay_prep.page_table_verified_this_batch
            del _replay_prep

            if deps.spec_settings is None:
                _whole_model_graph_requested = deps.whole_model_graphs_requested
                _max_bs, _all_rank_counts, _rank_counts_synced = resolve_decode_step_rank_batch_size(deps, batch=batch)
            else:
                _whole_model_graph_requested = False
                _max_bs, _all_rank_counts, _rank_counts_synced = len(batch), None, False

            _post_prep = prepare_decode_step_kv_and_profiling(deps,
                local_iteration=local_iteration,
                batch=batch,
                batch_sequences=batch_sequences,
                gpu_manager=gpu_manager,
                live_max_rank_bsz=int(deps.decode_state.current_decode_max_rank_batch_size or 0),
                live_rank_counts=deps.decode_state.current_decode_rank_token_counts,
                whole_model_graph_requested=_whole_model_graph_requested,
            )
            _nsys_forward_idx = _post_prep.nsys_forward_idx
            del _post_prep

            _forward_inputs.arguments = dict(deps=deps,
                batch=batch,
                batch_sequences=batch_sequences,
                new_tokens=new_tokens,
                max_bs=_max_bs,
                all_rank_counts=_all_rank_counts,
                local_iteration=local_iteration,
                nsys_forward_idx=_nsys_forward_idx,
                gpu_manager=gpu_manager,
                decode_step_graph=_decode_step_graph,
                sampling_residency=_sampling_residency,
                probe=_probe,
                whole_model_graph_requested=_whole_model_graph_requested,
            )
            _fwd_out = step_control.execute(_step_plan)
            new_tokens_out = _fwd_out.device_tokens
            _probe_tag = _fwd_out.forward_handle.probe_tag
            _new_token_counts = _fwd_out.device_token_counts
            del _fwd_out

        new_tokens = new_tokens_out
        _split_t1 = time.perf_counter()
        _fwd_ring.end(_fwd_slot, torch.cuda.current_stream(deps.torch_device), tag=_probe_tag)

        _rb_out = complete_decode_step_readback(deps,
            new_tokens=new_tokens,
            batch=batch,
            batch_sequences=batch_sequences,
            local_iteration=deps.decode_state.cumulative_decode_iterations,
            forward_start=forward_start,
            split_t0=_split_t0,
            split_t1=_split_t1,
            readback_ring=_readback_ring,
            new_token_counts=_new_token_counts,
            pending_step=_pending_step,
            step_split=_step_split,
            fwd_ring=_fwd_ring,
            probe=_probe,
            deadline_check=_check_step_wait_deadline,
            record_decode_launch=lambda event, _plan=_step_plan: step_control.launched(_plan, event),
            seal_decode_offloads=step_control.offload,
        )
        _pending_step = _rb_out.pending_step
        _rb_control = _rb_out.control
        _rb_ms_delta = _rb_out.forward_ms_delta
        if _rb_out.split_marks:
            _step_timer.forward(_rb_out.split_marks)
        del _rb_out
        if _rb_control == _READBACK_SHUTDOWN:
            handle_decode_cohort_shutdown(deps, pending_async_task)
            _step_timer.finish(_step_split)
            return decode_uuids, batch
        deps.decode_state.add_forward_time(_rb_ms_delta)
        _step_timer.mark("loop")
        _control_sequences = batch_sequences
        step_control.deliver(deps.decode_state.cumulative_decode_iterations, _control_sequences, deps.completion_outlet)
        _step_timer.mark("completion")
        if decode_uuids and not getattr(_executor, "retire_before_launch", False):
            # Overlap the next vote with this step's queued GPU work. Recurrent/TP decode must
            # retire its readback before snapshotting flags and the TP checksum.
            _next_flags = collect_step_control_flags(deps,
                step_control, async_dma, gpu_manager, _control_sequences,
                pending_load_uuids, pending_async_task, force_host_boundary,
            )
            step_control.vote(deps.decode_state.cumulative_decode_iterations + 1, _next_flags)
            _pending_vote_step_id = deps.decode_state.cumulative_decode_iterations + 1
        _step_timer.mark("scheduler")
        _step_timer.finish(_step_split)

    _teardown_deadline = make_step_wait_deadline(deps, deps.decode_state.cumulative_decode_iterations)
    if deps.decode_state.completion_delivery.drain(
        deadline_check=_teardown_deadline, shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
    ) is False:
        handle_decode_cohort_shutdown(deps, pending_async_task)
        return decode_uuids, batch
    finish_decode_round(deps,
        pending_step=_pending_step,
        pending_async_task=pending_async_task,
        step_counters=_step_counters,
        step_counters_interval_s=STEP_COUNTERS_INTERVAL_S,
        step_split=_step_split,
        fwd_ring=_fwd_ring,
        profile_capture=profile_capture,
        probe=_probe,
        deadline_check=_teardown_deadline,
        shutdown_probe=deps.rank_sync._cohort_shutdown_requested,
    )
    if deps.rank_sync._cohort_shutdown_requested():
        handle_decode_cohort_shutdown(deps, pending_async_task)
    else:
        deps.decode_state.bind_step_scheduler(None)
    return decode_uuids, batch
