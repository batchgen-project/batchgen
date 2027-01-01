"""Responsibility: Size KV pools and coordinate allocation, migration and release.
Owns: The rank-local binding to KVCapacityState and its update operations.
Depends on: KV managers, admission contexts, DMA and prefix state.
Out of scope: Decode scheduling and profiler control.

Process-lifetime state lives in ``KVCapacityState`` and is mutated directly by
the engine through single-writer mutators; no frozen ferry context or writeback
outcome bags cross the engine boundary. Operations that run inside an active
decode wave receive the shared ``DecodePhaseContext``; initialization,
teardown, watermark, and deferred-channel operations read/write the bound
``KVCapacityState`` directly and accept explicit scalar/collaborator keyword
arguments. Calling a state-owning operation on an unbound engine raises a clear
``RuntimeError`` via ``_require_kv_state()``.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Process-lifetime worker KV capacity, exact GPU page grants, GPU/Host KV pool binding, "
        "watermark, host-KV migration, deferred KV offload, page-table "
        "rebuild, and host-to-GPU load engine backed by KVCapacityState."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "KVCapacityEngine._kv_state",
        "KVCapacityEngine._node_runtime",
    ),
    "allowed_collaborators": (
        "batchgen.worker.bounded_collective",
        "batchgen.config.max_model_len",
        "batchgen.distributed.decode_dp_group",
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.kv_cache.dual_kv_cache_coordinator",
        "batchgen.kv_cache.gpu_paged_kv_manager",
        "batchgen.kv_cache.host_kv_health",
        "batchgen.kv_cache.host_kv_mananger_config",
        "batchgen.sequence.lifespan",
        "batchgen.runtime.native_loader",
        "batchgen.contracts.parallel_declaration",
        "batchgen.contracts.phase_lifecycle",
        "batchgen.ops.attention.mla.context_parallel",
        "batchgen.prefix_reuse.eviction",
        "batchgen.worker.state.query_book",
        "batchgen.worker.state.query_slots",
        "batchgen.sequence",
        "batchgen.worker.admission.context",
        "batchgen.worker.admission.plan",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.boundary",
        "batchgen.worker.decode",
        "batchgen.worker.server_config",
        "batchgen.worker.host_rebalancer",
        "batchgen.worker.indexing",
        "batchgen.worker.kda_lifecycle",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.kv_manager",
        "batchgen.worker.kv_migration_types",
        "batchgen.worker.kv_plan",
        "batchgen.worker.prefill",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.rank_context",
        "batchgen.worker.sync",
    ),
    "reads": (
        "async_dma.clear_pending_kv_appends",
        "async_dma.deferred_kv_append_wait_errors",
        "async_dma.pending_kv_append_tasks",
        "async_dma.pending_kv_append_tasks[].done",
        "async_dma.pending_kv_append_tasks[].wait",
        "async_dma.record_deferred_wait_errors",
        "async_dma.record_kv_append",
        "async_dma.retain_failed_kv_append_keepalives",
        "async_dma.take_deferred_wait_errors",
        "batch_sequences[].current_context_length",
        "batch_sequences[].global_idx",
        "counts.sum",
        "ctx.chunk_sizer",
        "ctx.core_engine",
        "ctx.core_engine.host_paged_kv_worker_view.allocate_pages_for_sequences",
        "ctx.core_engine.host_paged_kv_worker_view.auxiliary",
        "ctx.core_engine.host_paged_kv_worker_view.auxiliary.read_sequence_kv_to_cpu",
        "ctx.core_engine.host_paged_kv_worker_view.auxiliary.write_sequence_kv_from_cpu",
        "ctx.core_engine.host_paged_kv_worker_view.primary",
        "ctx.core_engine.host_paged_kv_worker_view.primary.read_sequence_kv_to_cpu",
        "ctx.core_engine.host_paged_kv_worker_view.primary.write_sequence_kv_from_cpu",
        "ctx.core_engine.host_paged_kv_worker_view.read_sequence_kv_to_cpu",
        "ctx.core_engine.host_paged_kv_worker_view.register_sequences",
        "ctx.core_engine.host_paged_kv_worker_view.release_sequence_pages",
        "ctx.core_engine.host_paged_kv_worker_view.write_sequence_kv_from_cpu",
        "ctx.facts",
        "ctx.gpu_kv",
        "ctx.gpu_kv._gpu_page_table_manager",
        "ctx.gpu_kv._sequences",
        "ctx.gpu_kv.capacity_snapshot",
        "ctx.gpu_kv.count_new_shared_pages",
        "ctx.gpu_kv.extend_pages_for_sequence",
        "ctx.gpu_kv.extend_pages_for_sequences",
        "ctx.gpu_kv.free_page_count_fast",
        "ctx.gpu_kv.free_pages_for_sequences",
        "ctx.gpu_kv.get_stats",
        "ctx.gpu_kv.is_initialized",
        "ctx.gpu_kv.rebuild_page_table",
        "ctx.gpu_resident",
        "ctx.host_view",
        "ctx.host_view.allocate_pages_for_sequences",
        "ctx.host_view.async_load_layer_paged_kv_to_device_dual",
        "ctx.host_view.async_load_owned_kv_pages_to_device_dual",
        "ctx.host_view.auxiliary",
        "ctx.host_view.auxiliary.read_sequence_kv_to_cpu",
        "ctx.host_view.auxiliary.write_sequence_kv_from_cpu",
        "ctx.host_view.get_stats",
        "ctx.host_view.primary",
        "ctx.host_view.primary.read_sequence_kv_to_cpu",
        "ctx.host_view.primary.write_sequence_kv_from_cpu",
        "ctx.host_view.read_sequence_kv_to_cpu",
        "ctx.host_view.register_sequences",
        "ctx.host_view.release_sequence_pages",
        "ctx.host_view.require_auxiliary",
        "ctx.host_view.supports_flat_2d_load",
        "ctx.host_view.views_by_group",
        "ctx.host_view.write_sequence_kv_from_cpu",
        "ctx.host_view_aux",
        "ctx.host_view_aux.async_append_decode_kv_to_host",
        "ctx.host_view_aux.read_sequence_kv_to_cpu",
        "ctx.host_view_aux.release_sequence_pages",
        "ctx.host_view_aux.unregister_sequences",
        "ctx.host_view_aux.write_sequence_kv_from_cpu",
        "ctx.lifecycle_observer",
        "ctx.prefix_coordinator",
        "ctx.prefix_coordinator.count_releasable_pages",
        "ctx.prefix_runtime",
        "ctx.prefix_runtime.group_specs",
        "ctx.sched",
        "ctx.sched.pool.get_sequence().PAGE_SIZE",
        "ctx.sched.pool.get_sequence().assign_buffer_slot",
        "ctx.sched.pool.get_sequence().assigned_rank",
        "ctx.sched.pool.get_sequence().commit_host_reservation",
        "ctx.sched.pool.get_sequence().current_context_length",
        "ctx.sched.pool.get_sequence().decode_dp_group",
        "ctx.sched.pool.get_sequence().decoded_length",
        "ctx.sched.pool.get_sequence().get_additional_gpu_pages_needed",
        "ctx.sched.pool.get_sequence().get_gpu_pages_for_initial_load",
        "ctx.sched.pool.get_sequence().get_reclaimable_gpu_pages",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().gpu_lookahead_pages",
        "ctx.sched.pool.get_sequence().gpu_pages_allocated",
        "ctx.sched.pool.get_sequence().grant_gpu_pages",
        "ctx.sched.pool.get_sequence().had_initial_gpu_reservation",
        "ctx.sched.pool.get_sequence().host_pages_allocated",
        "ctx.sched.pool.get_sequence().host_token_capacity",
        "ctx.sched.pool.get_sequence().kv_token_budget",
        "ctx.sched.pool.get_sequence().log_event",
        "ctx.sched.pool.get_sequence().prompt_length",
        "ctx.sched.pool.get_sequence().record_gpu_lookahead",
        "ctx.sched.pool.get_sequence().release_gpu_pages",
        "ctx.sched.pool.get_sequence().restore_migrated_lengths",
        "ctx.sched.pool.get_sequence().status",
        "ctx.sched.pool.get_sequence().validate_metadata",
        "engine_config.Basic_Config",
        "engine_config.Basic_Config.num_queries",
        "engine_config.Module_Batching_Config",
        "engine_config.Module_Batching_Config.attn_decoding_micro_batch_size",
        "engine_config.Module_Batching_Config.global_batch_size",
        "global_batch.get_sequence",
        "global_batch.get_sequence().current_context_length",
        "global_batch.get_sequence().decoded_length",
        "global_batch.get_sequence().get_gpu_pages_for_initial_load",
        "global_batch.get_sequence().global_idx",
        "global_batch.get_sequence().gpu_pages_allocated",
        "global_batch.get_sequence().grant_gpu_pages",
        "global_batch.get_sequence().had_initial_gpu_reservation",
        "global_batch.get_sequence().log_event",
        "global_batch.get_sequence().original_prompt_length",
        "global_batch.get_sequence().prompt_length",
        "global_batch.get_sequence().repair_context_identity",
        "global_batch.get_sequence().status",
        "global_batch.get_sequence().uuid",
        "global_batch.get_sequence().validate_metadata",
        "global_candidate_info.keys",
        "gpu_manager.auxiliary",
        "gpu_manager.clear_page_table",
        "gpu_manager.get_load_skip_leading_pages",
        "gpu_manager.is_initialized",
        "gpu_manager.owned_host_page_rows",
        "gpu_manager.primary",
        "gpu_manager.rebuild_page_table",
        "gpu_paged_kv_cache_manager.is_initialized",
        "host_worker_view.build_page_table",
        "k_tensor.dim",
        "k_tensor.unsqueeze",
        "kv_config.page_size_tokens",
        "kv_worker_view.async_append_decode_kv_to_host",
        "live_phase_key.phase",
        "manager.allocate_pages_for_sequences",
        "manager.allocate_pages_for_sequences_with_page_keys",
        "manager.auxiliary",
        "manager.export_active_sequence_page_counts",
        "manager.get_flat_2d_page_pointers_for_sequences",
        "manager.get_load_skip_leading_pages",
        "manager.get_padded_3d_page_pointers",
        "manager.get_prefix_gpu_share_stats",
        "manager.primary",
        "max_pages_per_sequence.tolist",
        "parallel_manager.admit",
        "pending_async_task.done",
        "pending_async_task.result",
        "pending_async_task.wait",
        "phase_state.bind_kv_append",
        "phase_state.bind_step",
        "pages_by_uuid.items",
        "pointers.aux_host_page_ids",
        "pointers.aux_host_page_offsets",
        "pointers.aux_k_ptrs",
        "pointers.aux_page_counts",
        "pointers.aux_total_pages_per_seq",
        "pointers.aux_v_ptrs",
        "pointers.primary_host_page_ids",
        "pointers.primary_host_page_offsets",
        "pointers.primary_k_ptrs",
        "pointers.primary_page_counts",
        "pointers.primary_total_pages_per_seq",
        "pointers.primary_v_ptrs",
        "pointers.sequence_tensor",
        "pool._layout",
        "pool._layout.k_page_bytes",
        "pool._layout.v_page_bytes",
        "pool.config",
        "pool.get_sequences_by_status",
        "pool.has_evicted",
        "pool.has_queueing",
        "pool[].current_context_length",
        "pool[].decoded_length",
        "pool[].global_idx",
        "pool[].gpu_pages_allocated",
        "pool[].had_initial_gpu_reservation",
        "pool[].reset_gpu_allocation",
        "pool[].status",
        "pool[].uuid",
        "pool_manager.config",
        "pool_manager.is_shared_page_key_mapped",
        "seq.assigned_rank",
        "seq.release_buffer_slot",
        "seq.status",
        "sequences_with_gpu_kv.mark_resident",
        "tensor.shape",
        "traj.trajectory_book",
        "traj.trajectory_book.page_count",
        "traj.trajectory_book.page_tokens",
        "v_tensor.dim",
        "v_tensor.unsqueeze",
        "worker_view.build_page_table",
        "worker_view.get_stats",
    ),
    "writes": (
        "core_engine.gpu_paged_kv_manager",
        "core_engine.gpu_paged_kv_manager_aux",
        "metrics[]",
    ),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "the provisional pool exists throughout graph capture; final sizing is read after capture and cached for the next pool creation.",
        "pending append tasks finish before tensor references are cleared or pages are reused; collective allocation preflight completes on every rank before its allocator mutation.",
        "failed append sources stay pinned in the round DMA channel before pending queues are cleared, even after deferred errors are consumed.",
        "completed or evicted host pages are released before host growth, and on-hold GPU pages before extension; loads use the remaining budget.",
    ),
}

import dataclasses as _dataclasses
import gc
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import torch
import torch.distributed as dist

from batchgen.config.max_model_len import (
    SequenceLengthCapacity,
    verify_max_model_len,
)
from batchgen.kv_cache.host_kv_health import format_host_kv_health
from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.admission.context import DecodePhaseContext, WaitOutcome
from batchgen.worker.admission.plan import (
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
    update_batch_status,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.boundary import BoundaryDecisionRequest, BoundarySeqMeta
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_gather,
    bounded_all_gather_object,
    bounded_all_reduce,
    bounded_barrier,
    drain_cuda_stream_bounded,
    make_wait_probe,
)
from batchgen.worker.decode import (
    DecodeCapacitySnapshot,
    reduce_decode_capacity_snapshot,
)
from batchgen.worker.host_rebalancer import HostKVRebalancer
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.kv_manager import (
    GPU_KV_POOL_HEADROOM_GB,
    KVCacheManager,
    KVStats,
    KVUtilizationRequest,
    MigrationCandidate,
    MigrationPlanRequest,
    PageTableCapacityRequest,
    WatermarkTriggerRequest,
)
from batchgen.worker.kv_migration_types import MigrationOp
from batchgen.worker.kv_plan import (
    NodeCapacityReport,
    credit_reclaimable_pages,
    effective_chunk_size,
    host_capacity_due,
    prefill_owner_demand_pages,
    provisional_pool_gb,
    verdict_node_capacity,
)
from batchgen.worker.prefill import (
    compute_prefill_host_reservation,
    host_owned_pages_after_sharing,
    prefill_host_reserve_page_deficit,
)
from batchgen.worker.prefix_reuse_state import (
    emit_prefix_cache_metric_for_ctx,
    prefix_host_resource_fields_for_ctx,
)
from batchgen.worker.rank_context import node_of_rank
from batchgen.worker.server_config import BATCHGEN_CB_DEBUG
from batchgen.worker.state.query_book import (
    QueryBook,
    QueryBookPoolCapacityError,
)
from batchgen.worker.state.query_slots import (
    refresh_query_book_entry,
    release_query_book_slot,
)

try:
    from batchgen.ops.attention.mla.context_parallel import (
        KVOwnership,
        local_page_delta,
        pages_on_rank,
    )
except ModuleNotFoundError:
    class KVOwnership:  # pragma: no cover - requires context_parallel module
        def __init__(self, group_size: int, interleave: int):
            raise ModuleNotFoundError(
                "context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
            )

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

try:
    from batchgen.contracts.parallel_declaration import (
        KV_CONTEXT_PARALLEL,
        KV_REPLICATED,
    )
except ImportError as exc:
    logging.warning(
        "batchgen.contracts.parallel_declaration unavailable (%s); using default KV layout constants",
        exc,
    )
    KV_REPLICATED = "replicated"
    KV_CONTEXT_PARALLEL = "context_parallel"

_KV_PREFLIGHT_GLOO_CACHE: Dict[Tuple[int, int], object] = {}


def _get_kv_preflight_gloo_group(world_size: int):
    """Return the shared persistent CPU Gloo group for boundary control-plane collectives."""
    from batchgen.worker.sync import get_cpu_control_group

    return get_cpu_control_group(world_size, dist_mod=dist)

if TYPE_CHECKING:
    from batchgen.kv_cache.dual_host_kv_coordinator import DualAsyncKVTask
    from batchgen.kv_cache.dual_kv_cache_coordinator import (
        DualKVCacheCoordinator,
    )
    from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVCacheManager


# Max per-rank in-decode batch. Bounds the MoE padded buffer (mtp = round_up(world_size *
# this)) so init does not OOM on a large candidate pool, and is the per-rank admission cap so
# the pre-reserved buffer never overflows at runtime. Raise to fill more GPU KV (memory permitting).
_MAX_DECODE_RANK_BSZ = int(os.environ.get("BATCHGEN_MAX_DECODE_RANK_BSZ", "128"))

# GPU KV cache size override (DEPRECATED: use --gpu-memory-frac CLI arg instead)
# If set, overrides the automatic calculation. Otherwise, size is computed as:
# gpu_kv_cache = GPU_mem * gpu_memory_frac - model_instance_size
_GPU_KV_CACHE_SIZE_OVERRIDE = os.environ.get("BATCHGEN_GPU_KV_CACHE_SIZE_GB")

# Optional gate for expensive/critical diagnostics (default off in production)
BATCHGEN_ENABLE_CRITICAL_DIAGS = os.environ.get('BATCHGEN_ENABLE_CRITICAL_DIAGS', '0') == '1'


def _normalize_aux_kv_entry(entry) -> tuple:
    """(layer_idx, k_tensor, v_tensor, scale_tensor) of a deferred aux append.

    A page-split FP8 aux region needs the fp32 per-token scales alongside the
    quantized keys, so a producer may append a 4-tuple; a bf16 AoS producer
    keeps appending a 3-tuple and gets ``scale_tensor=None``.
    """

    if len(entry) == 4:
        return tuple(entry)
    if len(entry) == 3:
        layer_idx, k_tensor, v_tensor = entry
        return layer_idx, k_tensor, v_tensor, None
    raise RuntimeError(
        "deferred aux KV entry must be (layer_idx, k_tensor, v_tensor) or "
        f"(layer_idx, k_tensor, v_tensor, scale_tensor); got {len(entry)} fields"
    )


class _TorchKVStatsBackend:
    """KV stats over two plain references; it never holds the worker.

    Constructed per ``_make_kv_cache_manager`` call from the frozen context's
    ``host_view`` and ``gpu_kv``, so each stats read sees exactly the objects
    the context snapshot carried.
    """

    def __init__(self, host_view, gpu_kv) -> None:
        self._host_view = host_view
        self._gpu_kv = gpu_kv

    def get_host_stats(self) -> KVStats:
        s = self._host_view.get_stats()
        return KVStats(
            num_free_pages=s.num_free_pages,
            num_used_pages=s.num_used_pages,
            num_total_pages=s.num_total_pages,
        )

    def get_gpu_stats(self) -> "Optional[KVStats]":
        m = self._gpu_kv
        if m is None:
            return None
        s = m.get_stats()
        return KVStats(
            num_free_pages=s.num_free_pages,
            num_used_pages=s.num_used_pages,
            num_total_pages=s.num_total_pages,
        )


@dataclass
class _DualKVLoadPointers:
    sequence_tensor: torch.Tensor
    primary_k_ptrs: torch.Tensor
    primary_v_ptrs: Optional[torch.Tensor]
    primary_page_counts: torch.Tensor
    aux_k_ptrs: torch.Tensor
    aux_v_ptrs: Optional[torch.Tensor]
    aux_page_counts: torch.Tensor
    primary_host_page_ids: Optional[torch.Tensor] = None
    aux_host_page_ids: Optional[torch.Tensor] = None
    primary_total_pages_per_seq: Optional[torch.Tensor] = None
    aux_total_pages_per_seq: Optional[torch.Tensor] = None
    primary_host_page_offsets: Optional[torch.Tensor] = None
    aux_host_page_offsets: Optional[torch.Tensor] = None


_PENDING_KDA_RESTORE_BY_STORE: Dict[int, object] = {}


def _abort_pending_kda_restore_for_store(kda_store) -> None:
    handle = _PENDING_KDA_RESTORE_BY_STORE.pop(id(kda_store), None)
    if handle is None:
        return
    from batchgen.worker import kda_lifecycle

    abort_fn = getattr(kda_lifecycle, "abort_restore_decode_states", None)
    if callable(abort_fn):
        abort_fn(handle)


def abort_pending_kda_restores() -> None:
    """Abort and clear every tracked pending async KDA decode restore."""
    if not _PENDING_KDA_RESTORE_BY_STORE:
        return
    handles = list(_PENDING_KDA_RESTORE_BY_STORE.values())
    _PENDING_KDA_RESTORE_BY_STORE.clear()
    from batchgen.worker import kda_lifecycle

    abort_fn = getattr(kda_lifecycle, "abort_restore_decode_states", None)
    if not callable(abort_fn):
        return
    for handle in handles:
        abort_fn(handle)


def _owned_host_page_id_tensor(
    gpu_manager, host_worker_view, global_ids: List[int], local_counts: List[int]
) -> torch.Tensor:
    """One pool's owned host page ids as the 2-D tensor the page-id load takes."""
    host_tables = host_worker_view.build_page_table(list(global_ids))
    rows = gpu_manager.owned_host_page_rows(host_tables, local_counts)
    width = max((len(row) for row in rows), default=0)
    tensor = torch.zeros(len(rows), max(width, 1), dtype=torch.int64)
    for i, row in enumerate(rows):
        if row:
            tensor[i, : len(row)] = torch.tensor(row, dtype=torch.int64)
    return tensor


def _loaded_page_bytes(pool, counts):
    layout = pool._layout
    return int(counts.sum()) * pool.config.num_layers * (
        layout.k_page_bytes + layout.v_page_bytes
    )


class KVCapacityEngine:
    """Process-lifetime KV capacity and layout engine owning ``KVCapacityState``."""

    def __init__(
        self,
        kv_state: Optional[KVCapacityState] = None,
        *,
        seq_table: Optional[Any] = None,
        async_dma: Optional[Any] = None,
    ) -> None:
        self._kv_state = kv_state
        self._seq_table = seq_table
        self._async_dma = async_dma
        self._node_runtime: Optional[Tuple[int, int, int, Any]] = None

    def bind_runtime(
        self, *, rank: int, world_size: int, local_world_size: int, torch_device: Any,
    ) -> None:
        """Bind node identity before core initialization allocates shared storage."""
        self._node_runtime = (rank, world_size, local_world_size, torch_device)

    @property
    def kv_state(self) -> Optional[KVCapacityState]:
        return self._kv_state

    def _require_kv_state(self) -> KVCapacityState:
        if self._kv_state is None:
            raise RuntimeError(
                "KVCapacityEngine operation requires a bound KVCapacityState "
                "(pass kv_state=... to KVCapacityEngine(...))"
            )
        return self._kv_state

    # ---- GPU KV pool sizing ------------------------------------------------

    def _calculate_gpu_kv_cache_size(
        self,
        *,
        rank: int,
        local_rank: int,
        torch_device: Any,
        gpu_memory_frac: float,
        draft_allocation_bytes: int = 0,
        resident_draft_allocation_bytes: int = 0,
    ) -> float:
        """
        Calculate GPU KV cache size based on actual GPU memory usage.

        Uses torch.cuda.mem_get_info() to get real memory usage after model is loaded.
        Formula: gpu_kv_cache = total_gpu_mem * gpu_memory_frac - used_mem

        This reserves (1-gpu_memory_frac) of total GPU memory for activations and overhead.

        IMPORTANT: Must be called in _initialize_core_components() right after model loading,
        BEFORE any inference (prefill/decode). If called during/after prefill, activation
        memory will be included in 'used_mem', resulting in incorrect (possibly negative) size.

        Rank 0 calculates and broadcasts to all ranks to ensure consistency.
        """
        # Check for environment variable override first
        if _GPU_KV_CACHE_SIZE_OVERRIDE is not None:
            gpu_kv_cache_gb = float(_GPU_KV_CACHE_SIZE_OVERRIDE)
            if rank == 0:
                logging.info(
                    f"[GPU-KV] Size from env override: {gpu_kv_cache_gb:.2f} GB "
                    f"(BATCHGEN_GPU_KV_CACHE_SIZE_GB)"
                )
            return gpu_kv_cache_gb

        # Rank 0 calculates, then broadcasts to all ranks
        if rank == 0:
            # Get actual GPU memory usage (after model is loaded)
            free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(local_rank)
            free_mem_gb = free_mem_bytes / (1024 ** 3)
            total_mem_gb = total_mem_bytes / (1024 ** 3)
            used_mem_gb = total_mem_gb - free_mem_gb
            used_mem_gb += (draft_allocation_bytes - resident_draft_allocation_bytes) / (1024 ** 3)

            # Formula: gpu_kv_cache = total * frac - used (single definition:
            # kv_plan.provisional_pool_gb).
            # This reserves (1-frac) of GPU memory for activations and overhead
            calculated_gb = provisional_pool_gb(
                total_mem_gb, gpu_memory_frac, used_mem_gb, floor_gb=None
            )
            # Ensure positive value: a non-positive remainder warns here and is
            # replaced by the 1 GB floor kv_plan substitutes.
            gpu_kv_cache_gb = provisional_pool_gb(
                total_mem_gb, gpu_memory_frac, used_mem_gb, floor_gb=1.0
            )
            if calculated_gb <= 0:
                logging.warning(
                    f"[GPU-KV] Calculated size is non-positive ({calculated_gb:.2f} GB). "
                    f"Total: {total_mem_gb:.2f} GB × frac: {gpu_memory_frac} - used: {used_mem_gb:.2f} GB. "
                    f"Using minimum 1 GB."
                )

            logging.info(
                f"[GPU-KV] Size calculated: {gpu_kv_cache_gb:.2f} GB "
                f"(total: {total_mem_gb:.2f} GB × frac: {gpu_memory_frac} - used: {used_mem_gb:.2f} GB)"
            )
        else:
            gpu_kv_cache_gb = 0.0

        # Broadcast from rank 0 to all ranks
        size_tensor = torch.tensor([gpu_kv_cache_gb], dtype=torch.float32, device=torch_device)
        dist.broadcast(size_tensor, src=0)
        gpu_kv_cache_gb = float(size_tensor.item())

        return gpu_kv_cache_gb

    def _kv_fixed_address_pool_available(self, *, local_rank: Any) -> bool:
        """Whether the KV pools can be carved from a reserved virtual range.

        CUDA VMM is the only implementation, and it needs an indexed device.
        Every serving path has one; CPU-only unit tests that build a manager
        directly keep the allocator-backed default.
        """
        return bool(torch.cuda.is_available() and isinstance(local_rank, int))

    def _initialize_gpu_kv_manager_fixed_size(
        self,
        *,
        rank: int,
        local_rank: int,
        huggingface_ckpt_name: str,
        kv_dtype: str = "bfloat16",
        gpu_kv_cache_size_gb: Optional[float] = None,
        torch_device: Any,
        gpu_memory_frac: float,
        _with_cuda_graph_page_table_capacity: Callable,
        _bind_gpu_paged_kv_manager: Callable[[object], None],
        draft_bytes_per_token: int = 0,
        decode_kv_shard: str = "replicated",
        decode_attn_tp_size: int = 1,
    ) -> GPUPagedKVCacheManager:
        """
        Initialize GPU KV manager with pre-determined fixed size.
        Called once at the start of decoding.

        For DSA models, splits the memory budget between primary (MLA) and
        auxiliary (indexer) caches, wrapping both in a DualKVCacheCoordinator.

        The pools are carved from one reserved virtual range per pool
        (``fixed_address_pool``), so the phase-switch lifecycle can hand their
        physical pages back to the driver for the prefill phase and map them
        again afterwards WITHOUT the pool base, the page-pointer tables or the
        page-table storage moving. A captured decode graph bakes those
        pointers, so releasing an allocator-backed pool under it would make the
        next replay read freed memory.
        """
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )
        from batchgen.kv_cache.gpu_paged_kv_manager import (
            GPUPagedKVCacheManager,
            GPUPagedKVConfig,
        )
        from batchgen.kv_cache.host_kv_mananger_config import (
            _resolve_indexer_profile,
            _torch_dtype_from_string,
            build_gpu_kv_config_fixed_size,
            is_dsa_model,
        )

        state = self._require_kv_state()

        # Calculate GPU KV cache size if not already provided or stored
        if gpu_kv_cache_size_gb is None:
            gpu_kv_cache_size_gb = state.gpu_kv_cache_size_gb
            if gpu_kv_cache_size_gb is None:
                gpu_kv_cache_size_gb = self._calculate_gpu_kv_cache_size(
                    rank=rank, local_rank=local_rank, torch_device=torch_device,
                    gpu_memory_frac=gpu_memory_frac,
                )
                state.update_gpu_pool_state(cache_size_gb=gpu_kv_cache_size_gb)

        def _kv_ownership_for(kv_config):
            if decode_kv_shard != KV_CONTEXT_PARALLEL:
                if decode_kv_shard != KV_REPLICATED:
                    raise ValueError(
                        f"unknown decode kv_shard {decode_kv_shard!r}"
                    )
                return None, None
            group = int(decode_attn_tp_size)
            ownership = KVOwnership(
                group_size=group, interleave=int(kv_config.page_size_tokens)
            )
            return ownership, int(rank) % group

        if is_dsa_model(huggingface_ckpt_name):
            # Split memory budget between primary MLA cache and auxiliary indexer cache.
            # Compute the ratio of bytes-per-page for primary vs auxiliary so both
            # get the same number of pages (they share the same page table).
            from batchgen.kv_cache.host_kv_mananger_config import (
                _resolve_profile,
            )
            primary_profile = _resolve_profile(huggingface_ckpt_name, kv_dtype=kv_dtype)
            aux_profile = _resolve_indexer_profile(huggingface_ckpt_name)

            primary_bytes_per_page = primary_profile.bytes_per_page() * primary_profile.num_layers
            aux_bytes_per_page = aux_profile.bytes_per_page() * aux_profile.num_layers
            combined_bytes_per_page = primary_bytes_per_page + aux_bytes_per_page

            total_bytes = int(gpu_kv_cache_size_gb * (1024 ** 3))
            num_pages = total_bytes // (combined_bytes_per_page
                                        + draft_bytes_per_token * primary_profile.page_size)

            primary_config = GPUPagedKVConfig(
                num_layers=primary_profile.num_layers,
                num_pages=num_pages,
                page_size_tokens=primary_profile.page_size,
                num_k_heads=primary_profile.num_k_heads,
                k_head_dim=primary_profile.k_head_dim,
                num_v_heads=primary_profile.num_v_heads,
                v_head_dim=primary_profile.v_head_dim,
                kv_dtype=_torch_dtype_from_string(primary_profile.kv_dtype),
                # Engine-layer -> cache-slot map, exactly as the dense builder
                # passes it. A fully-DSA model has None here (engine ==
                # physical); an interleaved sparse/linear model addresses BOTH
                # regions by engine layer id, and without the map the primary
                # pool bounds-checks engine ids against its physical slots and
                # refuses unmapped layers at the first decode-graph capture.
                logical_to_physical_layer=(
                    list(primary_profile.logical_to_physical_layer)
                    if getattr(primary_profile, "logical_to_physical_layer", None)
                    is not None
                    else None
                ),
            )
            primary_config = _with_cuda_graph_page_table_capacity(primary_config)
            aux_config = GPUPagedKVConfig(
                num_layers=aux_profile.num_layers,
                num_pages=num_pages,
                page_size_tokens=aux_profile.page_size,
                num_k_heads=aux_profile.num_k_heads,
                k_head_dim=aux_profile.k_head_dim,
                num_v_heads=aux_profile.num_v_heads,
                v_head_dim=aux_profile.v_head_dim,
                kv_dtype=_torch_dtype_from_string(aux_profile.kv_dtype),
                logical_to_physical_layer=(
                    list(aux_profile.logical_to_physical_layer)
                    if getattr(aux_profile, "logical_to_physical_layer", None) is not None
                    else None
                ),
            )
            aux_config = _with_cuda_graph_page_table_capacity(aux_config)

            fixed_addresses = self._kv_fixed_address_pool_available(local_rank=local_rank)
            ownership, ownership_rank = _kv_ownership_for(primary_config)
            primary = GPUPagedKVCacheManager(
                config=primary_config,
                device=local_rank,
                fixed_address_pool=fixed_addresses,
                kv_ownership=ownership,
                kv_ownership_rank=ownership_rank,
            )
            primary.initialize()
            auxiliary = GPUPagedKVCacheManager(
                config=aux_config,
                device=local_rank,
                fixed_address_pool=fixed_addresses,
                kv_ownership=ownership,
                kv_ownership_rank=ownership_rank,
            )
            auxiliary.initialize()
            manager = DualKVCacheCoordinator(primary, auxiliary)
            _bind_gpu_paged_kv_manager(manager)

            if rank == 0:
                primary_gb = (primary_bytes_per_page * num_pages) / (1024 ** 3)
                aux_gb = (aux_bytes_per_page * num_pages) / (1024 ** 3)
                logging.info(
                    f"[GPU-KV] DualKVCacheCoordinator initialized: "
                    f"{num_pages} pages, primary={primary_gb:.2f} GB (dim={primary_profile.k_head_dim}), "
                    f"auxiliary={aux_gb:.2f} GB (dim={aux_profile.k_head_dim})"
                )
            return manager
        else:
            config = build_gpu_kv_config_fixed_size(
                model_name=huggingface_ckpt_name,
                kv_dtype=kv_dtype,
                gpu_kv_cache_size_gb=gpu_kv_cache_size_gb,
            )
            if draft_bytes_per_token:
                # Target and private draft KV share one exact token budget.
                from dataclasses import replace
                total_bytes = int(gpu_kv_cache_size_gb * (1024 ** 3))
                target_page_bytes = config.num_layers * (config.num_k_heads * config.k_head_dim
                    + config.num_v_heads * config.v_head_dim) * config.page_size_tokens * torch.empty((), dtype=config.kv_dtype).element_size()
                config = replace(config, num_pages=total_bytes //
                    (target_page_bytes + draft_bytes_per_token * config.page_size_tokens))
            config = _with_cuda_graph_page_table_capacity(config)

            ownership, ownership_rank = _kv_ownership_for(config)
            manager = GPUPagedKVCacheManager(
                config=config,
                device=local_rank,
                fixed_address_pool=self._kv_fixed_address_pool_available(local_rank=local_rank),
                kv_ownership=ownership,
                kv_ownership_rank=ownership_rank,
            )
            manager.initialize()
            _bind_gpu_paged_kv_manager(manager)

            if rank == 0:
                logging.info(
                    f"[GPU-KV] Initialized: {gpu_kv_cache_size_gb:.2f} GB, {config.num_pages} pages"
                )

            return manager

    def _bind_gpu_paged_kv_manager(self, manager: Any, *, core_engine: Any) -> None:
        """Bind GPU KV manager to both ``KVCapacityState`` and ``core_engine``.

        If manager is a DualKVCacheCoordinator, the primary manager is bound
        to existing gpu_paged_kv_manager slots and the auxiliary (indexer) is
        bound to gpu_paged_kv_manager_aux slots.
        """
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        state = self._require_kv_state()
        if isinstance(manager, DualKVCacheCoordinator):
            if hasattr(core_engine, "gpu_paged_kv_manager"):
                core_engine.gpu_paged_kv_manager = manager.primary
            if hasattr(core_engine, "gpu_paged_kv_manager_aux"):
                core_engine.gpu_paged_kv_manager_aux = manager.auxiliary
        else:
            if hasattr(core_engine, "gpu_paged_kv_manager"):
                core_engine.gpu_paged_kv_manager = manager
        state.update_gpu_pool_state(manager=manager, pool_created=True)

    def _deployment_context_bound_tokens(
        self, *, model_context_length: Optional[int]
    ) -> int:
        """Longest context any sequence can reach for the life of this server.

        Admission clamps every sequence to `model_context_length`
        (`clamp_decode_to_context`, and the `ctx_lens >= model_context_length`
        completion test), so no decode step's `max_seqlen` can ever exceed it.
        That makes it the one DEPLOYMENT bound available to capture-time
        sizing: `max_input_length` / `max_decoding_length` are per-batch — set
        by `Init` and grown at admission — so sizing from them describes
        whichever batch happens to arrive first, not the deployment.

        `_initialize_core_components` sets it from the model config (131072
        default) before any KV pool or graph exists, so it is always available
        to the pool and capture paths. Returns 0 only before core init; the
        caller decides whether that is an error.
        """
        return int(model_context_length or 0)

    def _make_page_table_capacity_request(
        self,
        *,
        engine_config: Any,
        model_config: Any,
        args: Any,
        _deployment_context_bound_tokens: Callable[[], int],
        decode_graph_top_bucket: Optional[int],
    ) -> PageTableCapacityRequest:
        engine_module_global_batch_size: Optional[int] = None
        engine_module_attn_decoding_micro_batch_size: Optional[int] = None
        engine_basic_num_queries: Optional[int] = None
        engine_basic_decode_graph_max_bucket: Optional[int] = None
        if engine_config is not None:
            basic = engine_config.Basic_Config
            module_batching = engine_config.Module_Batching_Config
            engine_module_global_batch_size = module_batching.global_batch_size
            engine_module_attn_decoding_micro_batch_size = module_batching.attn_decoding_micro_batch_size
            engine_basic_num_queries = basic.num_queries
            # A whole-model decode graph addresses one page-table row per
            # sequence of its bucket; the planner's top bucket (e.g. recurrent
            # slot count > the 128 arg default) must fit.
            graph_buckets = getattr(basic, "decode_graph_buckets", None) or ()
            engine_basic_decode_graph_max_bucket = max(graph_buckets) if graph_buckets else None
        # Deployment bound first, model config second. `model_context_length`
        # is what admission clamps to, and it exists even when the config class
        # does not declare `max_position_embeddings` — a config that lacks the
        # field used to drop the bound from the candidate set entirely, leaving
        # the page table's token span at the first batch's
        # `max_input_length + max_decoding_length`. A graph captured against
        # that span then rejected every later, longer decode step.
        model_max_position_embeddings = _deployment_context_bound_tokens() or getattr(
            model_config, "max_position_embeddings", None
        )
        args_cuda_graph_max_bucket_size = getattr(args, "cuda_graph_max_bucket_size", None) if args is not None else None
        # The derived ladder can top out above the flag (at the per-rank
        # decode width); the page table must address every row of that bucket.
        if engine_config is None:
            decode_graph_top_bucket = None
        return PageTableCapacityRequest(
            engine_module_global_batch_size=engine_module_global_batch_size,
            engine_module_attn_decoding_micro_batch_size=engine_module_attn_decoding_micro_batch_size,
            engine_basic_num_queries=engine_basic_num_queries,
            model_max_position_embeddings=model_max_position_embeddings,
            args_cuda_graph_max_bucket_size=args_cuda_graph_max_bucket_size,
            engine_basic_decode_graph_max_bucket=engine_basic_decode_graph_max_bucket,
            decode_graph_top_bucket=decode_graph_top_bucket,
        )

    def _with_cuda_graph_page_table_capacity(self, request: PageTableCapacityRequest, config):
        return KVCacheManager.apply_page_table_capacity(
            request, config
        )

    def _init_gpu_kv_with_actual_size(
        self,
        *,
        rank: int,
        local_rank: int,
        torch_device: Any,
        gpu_memory_frac: float,
        phase: Optional[str],
        huggingface_ckpt_name: str,
        kv_dtype: str = "bfloat16",
        _with_cuda_graph_page_table_capacity: Callable,
        _bind_gpu_paged_kv_manager: Callable[[object], None],
        _verify_deployment_max_model_len: Callable[[float], None],
        draft_bytes_per_token: int = 0,
        draft_allocation_bytes: int = 0,
        resident_draft_allocation_bytes: int = 0,
        decode_kv_shard: str = "replicated",
        decode_attn_tp_size: int = 1,
    ) -> None:
        """
        Calculate actual GPU KV size AFTER model loading and initialize the manager.
        This replaces the theoretical estimation - must be called after _load_decode_model().

        Only runs the full calculation and initialization on the first call;
        subsequent calls skip if the manager is already initialized.
        """
        state = self._require_kv_state()

        # Skip if GPU KV manager is already initialized (subsequent decode iterations)
        manager = state.gpu_paged_kv_cache_manager
        if manager is not None and manager.is_initialized:
            return

        # The pool is sized from what is free once the decode model is in
        # place, so sizing it while the prefill phase is still resident
        # permanently charges that phase's bytes against decode capacity. On
        # the reuse lifecycle the size is then kept for the whole process,
        # which is exactly how an earlier startup-time sizing attempt ended up
        # with roughly half the pages the per-batch path got. Sizing therefore
        # only happens from the decode phase, after the prefill ring and the
        # prefill model have been released.
        if phase != "decode":
            raise RuntimeError(
                f"Rank {rank}: GPU KV pool sizing attempted in phase "
                f"{phase!r}; it must run from the decode phase so the "
                "measurement cannot charge prefill-only residency against the "
                "pool it then keeps"
            )

        # A reserved-range pool is never re-created: its virtual range is still
        # held and its page count was fixed by the sizing below on the first
        # decode configure, so a later decode phase maps the same pages back
        # instead of sizing a second, different pool. The reuse lifecycle has
        # already remapped inside its activation; this covers a rank that
        # rebuilds its decode instance, and keeps every rank's num_total_pages
        # identical, which the cross-rank capacity snapshot requires.
        if manager is not None and getattr(manager, "uses_fixed_address_pool", False):
            self._remap_reused_kv_pool(rank=rank)
            return

        # Measure-once-cache: once startup decode residency has been
        # measured, every later pool (re)creation reuses the cached size —
        # never a fresh measurement (contract invariant 1: the pool is
        # identical across decode rounds of the same server).
        if state.gpu_kv_cached_pool_gb is not None:
            gpu_kv_cache_size_gb = state.gpu_kv_cached_pool_gb
            # The previous pool's segments already returned to CUDA at destroy
            # (dedicated MemPool, whole-segment free). This flushes the
            # GENERAL cache's all-free segments (prefill transients) too, so
            # the full-size cudaMalloc below sees the maximum free memory. The
            # collection first drops tensors still held only by cycles, so
            # empty_cache can return their segments.
            torch.cuda.synchronize(torch_device)
            gc.collect()
            torch.cuda.empty_cache()
            # Later residency may consume the fraction's reserved slack, but
            # the verified pool itself must still fit. Name any shortfall
            # instead of silently shrinking the deployment's capacity.
            free_mem_gb = torch.cuda.mem_get_info(local_rank)[0] / (1024 ** 3)
            KVCacheManager.check_cached_pool_fits(
                gpu_kv_cache_size_gb, free_mem_gb, rank=rank
            )
            if rank == 0:
                logging.info(
                    f"[GPU-KV] Cached pool size: {gpu_kv_cache_size_gb:.2f} GB "
                    f"(startup budget; {free_mem_gb:.2f} GB free)"
                )
        else:
            # First startup decode entry: measure after weights are resident. The
            # remaining fraction is reserved for graph and eager allocations; it
            # is not counted as KV capacity. Every later entry uses the cache.
            torch.cuda.synchronize(torch_device)
            gc.collect()
            torch.cuda.empty_cache()

            free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(local_rank)
            free_mem_gb = free_mem_bytes / (1024 ** 3)
            total_mem_gb = total_mem_bytes / (1024 ** 3)
            used_mem_gb = total_mem_gb - free_mem_gb
            used_mem_gb += (draft_allocation_bytes - resident_draft_allocation_bytes) / (1024 ** 3)

            local_pool_gb = provisional_pool_gb(
                total_mem_gb, gpu_memory_frac, used_mem_gb, floor_gb=None
            )
            _verify_deployment_max_model_len(local_pool_gb)
            # Identical page counts are required by decode admission. The tightest
            # rank supplies the common pool, rather than rank zero's residency.
            size_tensor = torch.tensor([local_pool_gb], dtype=torch.float64, device=torch_device)
            dist.all_reduce(size_tensor, op=dist.ReduceOp.MIN)
            gpu_kv_cache_size_gb = float(size_tensor.item())

        manager = self._initialize_gpu_kv_manager_fixed_size(
            kv_dtype=kv_dtype,
            draft_bytes_per_token=draft_bytes_per_token,
            rank=rank, local_rank=local_rank, huggingface_ckpt_name=huggingface_ckpt_name,
            gpu_kv_cache_size_gb=gpu_kv_cache_size_gb, torch_device=torch_device,
            gpu_memory_frac=gpu_memory_frac,
            _with_cuda_graph_page_table_capacity=_with_cuda_graph_page_table_capacity,
            _bind_gpu_paged_kv_manager=_bind_gpu_paged_kv_manager,
            decode_kv_shard=decode_kv_shard,
            decode_attn_tp_size=decode_attn_tp_size,
        )
        if state.gpu_kv_cached_pool_gb is not None:
            state.update_gpu_pool_state(cache_size_gb=gpu_kv_cache_size_gb)
        else:
            # Freeze the measured startup pool for every mode before capture. A
            # lazy capture must not change it after L has been published. The
            # fraction's slack covers graph/eager allocations until startup can
            # measure those allocations at the per-rank cap.
            state.update_gpu_pool_state(
                cache_size_gb=gpu_kv_cache_size_gb,
                cached_pool_gb=gpu_kv_cache_size_gb,
                sizing_provisional=False,
            )

        if rank == 0:
            stats = manager.get_stats()
            logging.info(f"[GPU-KV] Initialized: {gpu_kv_cache_size_gb:.2f} GB, {stats.num_total_pages} pages")

    def _finalize_gpu_kv_pool_after_capture(
        self,
        gpu_manager: Any,
        *,
        rank: int,
        local_rank: int,
        torch_device: Any,
        gpu_memory_frac: float,
        whole_model_bucketing: Any,
    ) -> None:
        """Measure-once-cache finalization (semantic contract, POIS 2026-10-05).

        Called once, right after the full graph warmup/capture, while the
        PROVISIONAL pool is still allocated. The capture pass has materialized
        every persistent allocation (graph pools, static buffers, NCCL
        per-collective resources, JIT caches), so the steady residency is
        ``used - provisional_pool`` and the final pool is everything the memory
        fraction allows above it. The result is CACHED; every later pool
        (re)creation reuses it, making the pool identical across decode rounds
        (invariant 1) and retiring the fresh-server round-1 protocol.

        The size is the device total minus that steady residency minus the
        explicit ``GPU_KV_POOL_HEADROOM_GB``. ``gpu_memory_frac`` is NOT
        applied again here: its slack is what covers the graph footprint the
        PRE-capture measurement cannot see, and once that footprint is inside
        the measurement, re-applying the fraction charges it twice and parks
        ``(1 - frac) * total`` permanently free with no named consumer. The
        headroom constant is that consumer, measured and auditable.

        The current (first) round keeps the provisional pool: its sequences
        already hold pages, the captured graphs bake its addresses, and this
        codebase deliberately refuses to recapture after a configured capture
        (``_setup_cuda_graphs`` falls back to eager instead, and the reuse
        lifecycle raises), so the live pool cannot be resized under them. With
        the headroom sizing the provisional is the SMALLER pool (it still
        carries the unmeasured-graph slack), so round 1 is a conservative
        startup artifact, never an over-commitment. The cached size applies
        from the NEXT pool creation (the per-round destroy/recreate that
        already exists), from which point the page count is identical for
        every round.
        """
        state = self._require_kv_state()
        if not state.gpu_kv_sizing_provisional:
            return

        torch.cuda.synchronize(torch_device)
        torch.cuda.empty_cache()
        free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(local_rank)
        total_mem_gb = total_mem_bytes / (1024 ** 3)
        used_mem_gb = total_mem_gb - free_mem_bytes / (1024 ** 3)
        provisional_gb = state.gpu_kv_cache_size_gb
        steady_used_gb = used_mem_gb - provisional_gb

        final_gb = KVCacheManager.compute_final_pool_gb(
            total_mem_gb,
            used_mem_gb,
            provisional_gb,
        )

        # Broadcast rank 0's decision so every rank resizes identically.
        size_tensor = torch.tensor([final_gb], dtype=torch.float32, device=torch_device)
        dist.broadcast(size_tensor, src=0)
        final_gb = float(size_tensor.item())

        # Fail-loud floor (contract invariant 3).
        manager = state.gpu_paged_kv_cache_manager
        stats = manager.get_stats()
        bytes_per_page = (
            provisional_gb * (1024 ** 3) / max(stats.num_total_pages, 1)
        )
        final_pages = KVCacheManager.pool_pages_for_gb(final_gb, bytes_per_page)
        bucket_sizes = list(getattr(whole_model_bucketing, "bucket_sizes", []) or [1])
        floor_pages = KVCacheManager.pool_floor_pages(max(bucket_sizes))
        if final_gb <= 0 or final_pages < floor_pages:
            raise RuntimeError(
                f"[GPU-KV] Final pool below floor: {final_gb:.2f} GB "
                f"(~{final_pages} pages) < {floor_pages} pages required for the "
                f"largest decode bucket. Steady residency {steady_used_gb:.2f} GB "
                f"of {total_mem_gb:.2f} GB leaves nothing above the "
                f"{GPU_KV_POOL_HEADROOM_GB:.2f} GB pool headroom; fix the "
                "configuration."
            )

        # Cache only: the live round keeps the provisional pool (its sequences
        # hold pages and the captured graphs bake its addresses); every later
        # pool creation uses the cached final size.
        state.update_gpu_pool_state(
            cached_pool_gb=final_gb,
            sizing_provisional=False,
        )
        if rank == 0:
            logging.info(
                f"[GPU-KV] Finalized pool size: {final_gb:.2f} GB "
                f"(~{final_pages} pages; steady used {steady_used_gb:.2f} GB of "
                f"{total_mem_gb:.2f} GB; headroom {GPU_KV_POOL_HEADROOM_GB:.2f} GB; "
                f"provisional {provisional_gb:.2f} GB stays for this round, delta "
                f"{final_gb - provisional_gb:+.2f} GB; cached for every later pool "
                "creation)"
            )
            logging.info(
                "[GPU-KV] Pool margin is now the explicit %.2f GB headroom; "
                "gpu_memory_frac=%.3f bounds only the pre-capture provisional "
                "measurement (the frac-based final size would have been %.2f GB)",
                GPU_KV_POOL_HEADROOM_GB,
                gpu_memory_frac,
                provisional_pool_gb(
                    total_mem_gb, gpu_memory_frac, steady_used_gb, floor_gb=None
                ),
            )

    # ---- GPU KV pool handle, remap and region asserts ----------------------

    def _get_cuda_graph_gpu_manager(self, *, core_engine: Any):
        """Return the GPU KV manager object to use for CUDA graph setup."""
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if isinstance(manager, DualKVCacheCoordinator):
            return manager
        if manager is not None:
            return manager
        return getattr(core_engine, "gpu_paged_kv_manager", None)

    def _release_suspended_decode_kv_pool(
        self,
        *,
        rank: int,
        _destroy_gpu_paged_kv_cache: Callable[[], None],
    ) -> None:
        """Return the suspended decode KV pool's physical pages, keep its addresses.

        The decode graphs baked the pool bases, page-pointer tables and
        page-table storage, so a resumable decode instance must find them at
        the same virtual addresses; only the physical memory goes back to the
        driver for the prefill phase, and ``_remap_reused_kv_pool`` maps it
        again on resume.
        """
        state = self._require_kv_state()
        self._assert_kv_pool_addresses_are_fixed("decode->prefill", rank=rank)
        manager = state.gpu_paged_kv_cache_manager
        pages = manager.get_stats().num_total_pages if manager is not None else 0
        start = time.perf_counter()
        _destroy_gpu_paged_kv_cache()
        if manager is not None:
            logging.info(
                "[GPU-KV] rank=%d released the reserved KV pool's physical "
                "pages in %.3fs (%d pages, %.2f GB)",
                rank,
                time.perf_counter() - start,
                pages,
                state.gpu_kv_cache_size_gb,
            )

    def _remap_reused_kv_pool(
        self,
        *,
        rank: int,
    ) -> None:
        """P->D on the default lifecycle: map the KV pool back where it was.

        ``initialize()`` on a reserved-range pool maps fresh physical memory
        under the SAME virtual addresses, zeroes it the way a freshly built
        pool hands out zeroed pages, and refreshes the page-pointer tables in
        place. The pool is not resized: the page count is the
        one the first decode configure measured.

        Called from inside the activation so the pool is live before the
        capacity snapshot, before decode admission allocates a page and before
        a captured graph dereferences a pool pointer.

        A decode instance can be built before readiness (a pre-readiness
        startup pass), so its first activation precedes the first pool sizing.
        With no pool ever created in this process there is nothing to remap,
        and ``_init_gpu_kv_with_actual_size()``, which the caller runs next
        from the decode phase, sizes it. A pool that existed and is gone is a
        lifecycle bug and still fails here.
        """
        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if manager is None:
            if not state.gpu_kv_pool_created:
                return
            raise RuntimeError(
                f"Rank {rank}: prefill->decode activated a reused decode "
                "instance with no GPU KV manager although this process already "
                "created a GPU KV pool; the reserved pool must survive every "
                "phase switch"
            )
        self._assert_kv_pool_addresses_are_fixed("prefill->decode", rank=rank)
        if manager.pool_is_mapped:
            # decode -> decode returns before the activation, so this is only
            # reached if a future caller activates an already-active instance.
            return
        start = time.perf_counter()
        if torch.cuda.is_available():
            # VMM needs driver memory, including segments cached during prefill.
            torch.cuda.synchronize(manager.device)
            torch.cuda.empty_cache()
        manager.initialize()
        stats = manager.get_stats()
        logging.info(
            "[GPU-KV] rank=%d remapped the reserved KV pool in %.3fs (%d pages)",
            rank,
            time.perf_counter() - start,
            stats.num_total_pages,
        )

    def _assert_kv_pool_addresses_are_fixed(self, context: str, *, rank: int) -> None:
        """A reused decode instance requires an address-stable KV pool.

        Its captured graphs dereference the pool bases and page-pointer tables
        recorded at capture time. Releasing an allocator-backed pool under them
        would hand those addresses to the next allocation and the following
        replay would read someone else's memory, so an unsupported pool fails
        the switch instead of silently taking the old destroy/recreate path.
        """
        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if manager is None:
            return
        if not getattr(manager, "uses_fixed_address_pool", False):
            raise RuntimeError(
                f"Rank {rank}: {context} switch would release a GPU KV "
                "pool that is not held at fixed addresses while the decode "
                "instance is reused; its captured graphs bake the pool "
                "pointers, so the pool must be a reserved-range pool"
            )

    def _assert_kv_region_mapped(self, context: str, *, rank: int) -> None:
        """Before decode configure and replay the KV pool is mapped.

        Decode admission reads live all-rank capacity through it (#424) and the
        decode graphs bake its pointers, so the activation maps the pool back
        before either can run.

        The one exception is a process that has never created a pool: a decode
        instance built before readiness is activated before the first sizing,
        which ``_init_gpu_kv_with_actual_size()`` performs right after this
        check, before admission or capture can read it.
        """
        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if manager is None and not state.gpu_kv_pool_created:
            return
        if manager is None or not manager.is_initialized:
            raise RuntimeError(
                f"Rank {rank}: {context} switch left the GPU KV region "
                "unmapped while phase instances are reused; decode admission "
                "reads live capacity through it and the decode graphs bake its "
                "pointers"
            )
        if not manager.pool_is_mapped:
            raise RuntimeError(
                f"Rank {rank}: {context} switch left the GPU KV pool's "
                "physical pages unmapped at their reserved addresses; a decode "
                "replay or capacity read would touch unmapped device memory"
            )

    def _assert_kv_region_released(self, context: str, *, rank: int) -> None:
        """After decode->prefill the KV pool's physical pages are back.

        The addresses stay reserved — that is what lets the activation map the
        same range again — but the pages themselves belong to the prefill phase
        until then. A pool still mapped here is the cleanup bug this lifecycle
        exists to avoid: the prefill phase would run with the whole decode KV
        pool charged against it.
        """
        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if manager is None:
            # Never created: a lifetime whose decode phase has not sized a pool
            # yet has nothing to release.
            return
        if manager.pool_is_mapped:
            raise RuntimeError(
                f"Rank {rank}: {context} switch left the GPU KV pool "
                "mapped; prefill needs its physical pages back, and the "
                "reserved addresses are what make the remap free"
            )

    # ---- Node memfd identity -----------------------------------------------

    def exchange_node_memfd_identity(self, pid: int, fd: int) -> Tuple[int, int]:
        """Publish this rank's ``input_ids`` memfd identity, take its node's.

        COLLECTIVE, one per pool generation, issued identically by every rank on
        every path. It REPLACES the post-create barrier ``allocate_node_shared_int64``
        used to run: an all_gather cannot deliver on any rank before every rank
        has entered, so the creator's memfd is guaranteed to exist — and to be
        sized — by the time an attacher reads its pid and fd. Non-creators
        contribute ``fd=-1``, which is never selected.

        The all_gather did not move: it is the same single collective, in the
        same statement position, inside the same ``inference_mode(False)``
        block.
        """
        if self._node_runtime is None:
            raise RuntimeError("bind_runtime must precede node memfd exchange")
        rank, world_size, local_world_size, torch_device = self._node_runtime
        # Pool allocation can run inside InferenceMode (see the buffer creation
        # in allocate_node_shared_int64); the collective writes into `gathered`.
        with torch.inference_mode(False):
            identity = torch.tensor(
                [pid, fd], dtype=torch.int64, device=torch_device
            )
            gathered = [torch.zeros_like(identity) for _ in range(world_size)]
            dist.all_gather(gathered, identity)
            # Pre-`rank_ctx`: this collective runs inside core initialization.
            creator_rank = (
                node_of_rank(rank, local_world_size) * local_world_size
            )
            creator = gathered[creator_rank]
            return int(creator[0].item()), int(creator[1].item())

    # ---- KV stats ----------------------------------------------------------

    def _make_kv_cache_manager(self, ctx) -> KVCacheManager:
        """Build a fresh manager from the context's two KV handles.

        NOT a verbatim move: the former body cached one ``KVCacheManager`` on
        the worker behind a backend that closed over the worker and read
        ``host_paged_kv_worker_view`` and ``gpu_paged_kv_cache_manager`` at
        call time. The frozen context carries exactly those two references,
        snapshotted by the delegator on every call, so a fresh manager per
        call reads the same objects at the same moments without ever holding
        the worker.
        """
        return KVCacheManager(
            backend=_TorchKVStatsBackend(ctx.host_view, ctx.gpu_kv)
        )

    def _make_kv_utilization_request(self, ctx) -> KVUtilizationRequest:
        """Snapshot the utilization request from the decode phase context."""
        return KVUtilizationRequest(
            rank=ctx.facts.rank,
            world_size=ctx.facts.world_size,
            local_rank=ctx.facts.local_rank,
            num_gpus_per_node=ctx.facts.local_world_size,
            global_batch=ctx.sched.pool,
        )

    def _get_host_kv_free_pages(self, ctx) -> int:
        """Get current free pages from host KV cache via KVCacheManager."""
        return self._make_kv_cache_manager(ctx).get_host_free_pages()

    def _get_host_kv_utilization(self, ctx) -> Dict[str, int]:
        """Get per-node host KV utilization via KVCacheManager."""
        native_obj = self._make_kv_cache_manager(ctx).get_host_utilization(
            self._make_kv_utilization_request(ctx)
        )
        return _dataclasses.asdict(native_obj)

    def _gather_host_kv_stats_by_node(
        self, ctx, worker_view: Optional[object], *, need_reclaimable: bool = True,
        deadline_check=None, shutdown_probe=None,
    ) -> List[Dict[str, int]]:
        """Gather one host-KV pool stat record per node.

        Host KV is shared by ranks on the same node, not globally. Rank 0 uses
        these per-node stats to plan dynamic host growth against the same pool
        that each owner rank will later allocate from.

        Each record also carries the retained prefix pages the node can reclaim
        right now (resident, no live attachment, no pending load): growth may
        consume them exactly as prefill admission does, and the boundary's
        growth phase releases them on demand before the fresh capacity
        preflight. Zero when the prefix cache is off or no row needs growth.
        """
        from batchgen.worker.bounded_collective import (
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary KV gather_host_kv_stats_by_node", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        num_nodes = ctx.facts.rank_ctx.num_nodes
        report_free = 0
        report_total = 0
        report_reclaimable = -1
        report_node = -1
        if worker_view is not None and ctx.facts.local_rank == 0:
            try:
                stats = worker_view.get_stats()
                report_node = ctx.facts.rank_ctx.node_of(ctx.facts.rank)
                report_free = int(stats.num_free_pages)
                report_total = int(stats.num_total_pages)
                report_reclaimable = (
                    max(0, int(ctx.prefix_coordinator.count_releasable_pages(0)))
                    if (
                        need_reclaimable
                        and ctx.facts.enable_prefix_cache
                        and ctx.prefix_coordinator is not None
                    )
                    else 0
                )
            except Exception:
                # Carry a rank-local stats failure through the collective so
                # peers do not block while this rank raises before all-gather.
                logging.exception("Rank %s: host-KV stats snapshot failed", ctx.facts.rank)
                report_node = -2
                report_free = -1
                report_total = -1
                report_reclaimable = -1

        if num_nodes == 1 and ctx.facts.local_rank == 0:
            if report_node == -2:
                raise RuntimeError(
                    "[SCHED_INVARIANT] host-KV stats snapshot failed on one or more ranks"
                )
            if report_node >= 0:
                return [{
                    'node_id': report_node,
                    'num_free_pages': report_free,
                    'num_total_pages': report_total,
                    'num_reclaimable_pages': report_reclaimable,
                }]
            return [{
                'node_id': 0,
                'num_free_pages': 0,
                'num_total_pages': 0,
                'num_reclaimable_pages': 0,
            }]

        if probe is not None and str(ctx.facts.device).startswith("cuda"):
            if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
        stats_tensor = torch.tensor(
            [report_node, report_free, report_total, report_reclaimable],
            dtype=torch.int64,
            device=ctx.facts.device,
        )
        gathered = [torch.zeros_like(stats_tensor) for _ in range(ctx.facts.world_size)]
        if probe is None:
            dist.all_gather(gathered, stats_tensor)
        else:
            if not bounded_all_gather(gathered, stats_tensor, probe=probe):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
        if any(int(item[0].item()) == -2 for item in gathered):
            raise RuntimeError(
                "[SCHED_INVARIANT] host-KV stats snapshot failed on one or more ranks"
            )

        per_node_stats = []
        reports_by_node = {}
        for item in gathered:
            node_id = int(item[0].item())
            if node_id >= 0:
                reports_by_node[node_id] = {
                    'node_id': node_id,
                    'num_free_pages': int(item[1].item()),
                    'num_total_pages': int(item[2].item()),
                    'num_reclaimable_pages': int(item[3].item()),
                }

        for node in range(num_nodes):
            per_node_stats.append(reports_by_node.get(node, {
                'node_id': node,
                'num_free_pages': 0,
                'num_total_pages': 0,
                'num_reclaimable_pages': 0,
            }))

        return per_node_stats

    def _get_host_kv_total_pages(self) -> int:
        """This node's shared Host-KV pool size in pages."""
        state = self._require_kv_state()
        return int(state.host_paged_kv_worker_view.get_stats().num_total_pages)

    def _log_host_kv_health(self, *, node_id: Any) -> None:
        """Log the audited health of this node's host-KV region(s).

        One line per region: the used-page identity, the sequence-table
        occupancy, and the region's lifetime counters (see
        ``batchgen.kv_cache.host_kv_health``). ``get_audited_stats()`` is
        O(table + pages) under both region locks; call this only from the
        periodic heartbeat.
        """
        state = self._require_kv_state()
        view = state.host_paged_kv_worker_view
        if view is None:
            return

        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )

        if isinstance(view, DualHostKVCoordinator):
            regions = (
                ("primary", view.primary),
                ("aux", view.require_auxiliary("host-KV health")),
            )
        else:
            regions = (("host", view),)
        for name, region_view in regions:
            logging.info(
                f"[HOST_KV] node={node_id} "
                f"{format_host_kv_health(name, region_view.get_audited_stats())}"
            )

    # ---- Decode cap and host views -----------------------------------------

    def _max_decode_rank_bsz(
        self,
        *,
        engine_config: Any,
        args: Any,
        decode_attn_tp_size: int,
        _whole_model_decode_graphs_requested: Callable[[], bool],
    ) -> int:
        """Per-rank in-decode cap: the generic guard, lifted to the planner's
        per-node cap when a TP-group model (every rank holds the same rows)
        plans more slots than the guard — e.g. sharded latent projections
        planning 160 rows per node.

        The legacy BATCHGEN_MAX_RANK_BSZ env name sizes legacy paged-state
        padding separately; silently diverging values corrupt the padded
        buffer contract, so both names must agree when both are set."""
        explicit = os.environ.get("BATCHGEN_MAX_DECODE_RANK_BSZ")
        legacy = os.environ.get("BATCHGEN_MAX_RANK_BSZ")
        if explicit is not None and legacy is not None and explicit != legacy:
            raise RuntimeError(
                "BATCHGEN_MAX_DECODE_RANK_BSZ and BATCHGEN_MAX_RANK_BSZ "
                "must match when both are set"
            )
        planned = int(getattr(
            engine_config.Module_Batching_Config, "MoE_decoding_micro_batch_size", 0,
        ) or 0)
        if decode_attn_tp_size > 1 and planned > _MAX_DECODE_RANK_BSZ:
            return planned
        if explicit is None and legacy is None:
            # On a whole-model-graph deployment the bucket flag is the width
            # knob: raising --cuda-graph-max-bucket-size widens decode with it,
            # so capture above the admission width cannot exist (the bucket
            # set and this width share one source). An explicit env cap or a
            # TP-planner value still wins above.
            flag_bucket = int(getattr(
                args, "cuda_graph_max_bucket_size", 0,
            ) or 0)
            if (
                flag_bucket > _MAX_DECODE_RANK_BSZ
                and _whole_model_decode_graphs_requested()
            ):
                return flag_bucket
        return _MAX_DECODE_RANK_BSZ

    def _mirror_group_host_page_tables(self, ctx, uuids: List[str], *, deadline_check=None, shutdown_probe=None) -> None:
        """Re-install the serve-group leader's host page tables on its followers.

        Every rank reads and writes host KV through its own worker-view page
        table, but only the group leader grows a sequence's chain in the
        shared host region. After a decode-time growth the followers copy the
        leader's tables for the grown rows; nothing else is mirrored (prefix
        attachments, pool segments and trajectory state belong to prefill).

        No-op for G==1. For G>1 every rank reaches the one collective: the
        growth decision is identical on all ranks while ``uuids`` is not.
        """
        from batchgen.worker.bounded_collective import (
            bounded_all_gather_object,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary KV mirror_group_host_page_tables", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        group_size = ctx.facts.attn_tp_size
        if group_size <= 1:
            return
        from batchgen.distributed.decode_dp_group import (
            host_kv_owner_rank,
            host_page_table_payload,
            install_host_page_tables,
            require_serve_group_within_node,
        )

        require_serve_group_within_node(group_size, ctx.facts.local_world_size)

        host_views = self._host_views_by_group(ctx)
        payload = None
        if uuids and all(
            ctx.facts.rank_ctx.owns_host_kv(ctx.sched.pool.get_sequence(uuid))
            for uuid in uuids
        ):
            payload = host_page_table_payload(ctx.sched.pool, host_views, uuids)

        gathered = [None] * ctx.facts.world_size
        if probe is None:
            dist.all_gather_object(gathered, payload)
        else:
            completed, gathered = bounded_all_gather_object(payload, world_size=ctx.facts.world_size, device=ctx.facts.device, probe=probe)
            if not completed:
                raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")

        leader = host_kv_owner_rank(ctx.facts.rank // group_size, group_size)
        if leader == ctx.facts.rank:
            return
        entry = gathered[leader]
        if entry is None:
            if uuids:
                raise RuntimeError(
                    f"Rank {ctx.facts.rank}: serve-group leader {leader} mirrored "
                    f"no host KV for the {len(uuids)} sequences this rank serves"
                )
            return
        install_host_page_tables(host_views, entry)

    def _release_host_kv_pages_for_batch(
        self,
        ctx,
        uuids: List[str],
        *,
        remaining_decode_uuids: List[str],
        rebuild_page_table: bool = True,
    ) -> None:
        """Release host KV pages for completed sequences owned by this rank.

        NOTE: This function only releases HOST KV pages. GPU KV pages should be
        released separately by calling _release_gpu_kv_pages() BEFORE this function.

        ``remaining_decode_uuids`` is the caller's statement of which sequences
        remain in decode after this release, in any order. The caller provides
        it so this function never reads sequence status (a boundary can then
        apply all of its status changes at one point). Rows not held locally
        and rows being released here are filtered out below before the GPU
        page-table rebuild.
        """
        if not uuids:
            return

        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )

        # Keep lifecycle mutations on the worker-owned view.  For DSA this is the
        # DualHostKVCoordinator; the engine keeps only its primary view for the
        # attention wrapper and must not be used to release a sequence by itself.
        worker_view = ctx.host_view
        if worker_view is None:
            worker_view = getattr(ctx.core_engine, "host_paged_kv_worker_view", None)
        if worker_view is None:
            logging.warning("Host paged KV worker view is unavailable")
            return
        
        my_uuids = [uuid for uuid in uuids if uuid in ctx.sched.seq_table.uuid_to_local]

        # Host KV is ONE run-namespaced per-node SHARED shm region keyed
        # by global_idx. Under Option 1 (G>1) all G ranks of a group hold the uuid
        # in _uuid_to_local_map, so releasing on every rank double-frees the single
        # shared entry -- the first releaser tombstones it and the rest raise
        # "Sequence ID ... not found during release". Release the shared entry on
        # EXACTLY the group leader (_owns_host_kv). G==1: host_release_uuids ==
        # my_uuids, so the validated single-owner path is byte-identical.
        host_release_uuids = [
            uuid for uuid in my_uuids
            if ctx.facts.rank_ctx.owns_host_kv(ctx.sched.pool.get_sequence(uuid))
        ]

        if host_release_uuids:
            global_sequence_ids = [
                ctx.sched.pool.get_sequence(uuid).global_idx
                for uuid in host_release_uuids
            ]

            logging.debug(f"Rank {ctx.facts.rank}: Releasing host KV pages for global_idx: {global_sequence_ids}")

            # NOTE: GPU KV pages should already be released by caller
            # Do NOT call _release_gpu_kv_pages here to avoid double-free

            # Release host KV pages through the mirrored coordinator when DSA is
            # active.  It owns both primary and auxiliary page tables.
            worker_view.release_sequence_pages(global_sequence_ids)
            # A model with an aux region OUTSIDE the coordinator (e.g.
            # separate indexer keys) releases it explicitly; the dual
            # coordinator already mirrored its own aux above.
            aux_view = ctx.host_view_aux
            if aux_view is not None and not isinstance(
                worker_view, DualHostKVCoordinator
            ):
                aux_view.release_sequence_pages(global_sequence_ids)
            self._release_prefix_cache_attachments(ctx, global_sequence_ids)
            # A completed row's per-sequence KDA record pages go back
            # to the Host pool in the SAME step as its KV chain -- releasing
            # one without the other would be the forbidden half-state.
            from batchgen.worker import kda_lifecycle
            kda_lifecycle.release_records(
                ctx.sched.trajectories.kda_record_store,
                global_sequence_ids,
                rank=ctx.facts.rank,
                where="completion host release",
            )

        # The G-1 followers of a serve group never touched the shared pages, but
        # they do hold the leader's page table MIRRORED into their own view plus
        # a mirrored prefix state. Drop those rank-local records too, or the next
        # register of the same global_idx finds a stale row. unregister_sequences
        # only edits the view's own HostKVPageTable; the pages themselves were
        # freed exactly once, by the leader above. A mirrored prefix state has
        # lookup_result=None (no attachment handle, so no coordinator call) and a
        # follower owns no pool segment refs, so the shared release path inside
        # _release_prefix_cache_attachments is a no-op here. G==1: the local-map
        # owner IS the host-KV owner, so this list is always empty.
        mirror_release_uuids = [
            uuid for uuid in my_uuids
            if not ctx.facts.rank_ctx.owns_host_kv(ctx.sched.pool.get_sequence(uuid))
        ]
        if mirror_release_uuids:
            mirror_global_ids = [
                ctx.sched.pool.get_sequence(uuid).global_idx
                for uuid in mirror_release_uuids
            ]
            for view in self._host_views_by_group(ctx).values():
                view.unregister_sequences(mirror_global_ids)
            # An aux region OUTSIDE the prefix groups (e.g. separate indexer
            # keys) holds follower rows too; dropping only the group views
            # would leave stale aux rows behind for the next use of the same
            # global id.
            aux_view = ctx.host_view_aux
            if aux_view is not None and not isinstance(
                ctx.host_view,
                DualHostKVCoordinator,
            ):
                aux_view.unregister_sequences(mirror_global_ids)
            self._release_prefix_cache_attachments(ctx, mirror_global_ids)
            # Follower side: the record pages are the owner's; this
            # rank only drops its adopted mirror entries.
            from batchgen.worker import kda_lifecycle
            kda_lifecycle.release_records(
                ctx.sched.trajectories.kda_record_store,
                (),
                mirror_global_ids,
                rank=ctx.facts.rank,
                where="completion mirror release",
            )

        # GPU page table is PER-RANK (GPU KV is replicated across the group's G
        # ranks under Option 1), so EVERY rank that held these sequences rebuilds
        # its own remaining page table -- keyed on my_uuids, not the leader subset.
        if locals().get("rebuild_page_table", True) and my_uuids:
            manager = ctx.gpu_kv
            if manager is not None and manager.is_initialized:
                remaining_global_ids = []
                for uuid in remaining_decode_uuids:
                    if uuid in ctx.sched.seq_table.uuid_to_local and uuid not in my_uuids:
                        seq = ctx.sched.pool.get_sequence(uuid)
                        remaining_global_ids.append(seq.global_idx)

                if remaining_global_ids:
                    remaining_global_ids.sort()
                    manager.rebuild_page_table(remaining_global_ids)

    def _release_prefix_cache_attachments(
        self, ctx, global_sequence_ids: Sequence[int]
    ) -> None:
        if not ctx.facts.enable_prefix_cache:
            return
        sequence_ids = [int(sequence_id) for sequence_id in global_sequence_ids]
        # A trajectory attachment that never reached its restore leaves
        # through the same seam, so a rejected wave, a rolled back allocation
        # and a completed row all return the live count to zero.
        ctx.sched.trajectories.release_attachments(sequence_ids, rank=ctx.facts.rank)
        # A pass that died between the config-time arena reservation and the
        # post-barrier finalize never installed a record, so its arena is
        # holding Host pages nothing names. Every such path goes through here.
        ctx.sched.trajectories.rollback_reservations(sequence_ids, rank=ctx.facts.rank)
        for sequence_id in sequence_ids:
            self._release_pool_segment_refs(ctx, sequence_id)
            state = ctx.sched.prefix.pop_state(sequence_id)
            if state is None:
                continue
            for handle in (*state.commit_attachment_handles, state.attachment_handle):
                if handle:
                    ctx.prefix_coordinator.release_attachment(handle)

    def _release_pool_segment_refs(self, ctx, global_id: int) -> None:
        """Release pool pseudo-sids through the PrefixReuseState owner."""
        from batchgen.worker.prefix_reuse_state import release_pool_segments

        # One freed segment at a time: its Host pages go before the next
        # segment is counted down. Host views are fetched per freed segment,
        # so a sequence that frees nothing never touches them.
        for sid in ctx.sched.prefix.release_pool_segment_refs(int(global_id)):
            release_pool_segments(self._host_views_by_group(ctx), [sid])

    def _host_views_by_group(self, ctx) -> dict:
        """One Host-KV worker view per prefix-cache KV group.

        A DSA model keeps group 0 (MLA latent) in the primary region and group 1
        (indexer keys) in the auxiliary one, so every prefix-cache Host page
        operation has to run on both. Every other model has one region.
        """
        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )

        if isinstance(ctx.host_view, DualHostKVCoordinator):
            views = ctx.host_view.views_by_group()
        else:
            view = ctx.host_view
            if view is None:
                view = ctx.core_engine.host_paged_kv_worker_view
            views = {0: view}
        runtime = ctx.prefix_runtime
        if runtime is not None and len(runtime.group_specs) != len(views):
            raise RuntimeError(
                "prefix cache groups do not match the Host KV regions: "
                f"groups={len(runtime.group_specs)}, views={len(views)}"
            )
        return views

    # ---- Host-KV watermark -------------------------------------------------

    def _make_watermark_trigger_request(
        self,
        node_stats: List[dict],
        *,
        host_kv_watermark: int,
        enable_host_kv_eviction: bool,
        pool: Any,
        deferred_free_pages_floor: Optional[int] = None,
    ) -> WatermarkTriggerRequest:
        """Snapshot the declared state `plan_watermark_trigger` consumes."""
        return WatermarkTriggerRequest(
            node_stats=tuple(node_stats),
            host_kv_watermark=host_kv_watermark,
            has_queued=pool.has_queueing(),
            # The eviction flag stays the left operand: a deployment without
            # eviction never asks the pool whether anything was evicted.
            has_evicted=enable_host_kv_eviction and pool.has_evicted(),
            deferred_free_pages_floor=deferred_free_pages_floor,
        )

    def _credit_reclaimable_prefix_pages(
        self, ctx, stats: Dict[str, int]
    ) -> Dict[str, int]:
        """Report reclaimable retained prefix pages as free, not as pressure.

        The Host allocator's counters are already PHYSICAL: a prefix several
        sequences attach is one allocation and is charged to ``used`` exactly
        once, so this node's utilisation never double-counts a shared page.
        What it cannot distinguish is a page holding live KV from a page
        holding a RETAINED prefix that nobody is reading -- a copy the prefix
        cache keeps for a future hit and that admission reclaims on demand,
        which is why ``per_node_host_reclaimable`` already counts it as part of
        the admission budget.

        Left as ``used``, those pages hold free% under the watermark forever,
        so a pool filled with retained prefixes never preempts decode for
        prefill -- the one situation the trigger exists for. Crediting them
        here (and only here, so the legacy/native utilisation parity check
        keeps comparing the raw counters) makes the trigger see the capacity
        admission would actually get.

        Read only when work is waiting: the trigger cannot fire otherwise, and
        the count is an O(max_nodes) scan under the coordinator's lock.
        """
        if not ctx.facts.enable_prefix_cache:
            return stats
        coordinator = ctx.prefix_coordinator
        if coordinator is None:
            return stats
        waiting = ctx.sched.pool.has_queueing() or (
            ctx.facts.enable_host_kv_eviction and ctx.sched.pool.has_evicted()
        )
        if not waiting:
            return stats
        return credit_reclaimable_pages(
            stats, int(coordinator.count_releasable_pages(0))
        )

    # ---- Host capacity -----------------------------------------------------

    def _host_capacity_due_local(self, ctx, batch: List[int], *,
        _is_sequence_completed: Callable[[object], bool],
    ) -> bool:
        """Whether a local decode row needs planning before its next forward."""
        for local_idx in batch:
            uuid = ctx.sched.seq_table.local_to_uuid.get(local_idx)
            if uuid is None:
                continue
            seq = ctx.sched.pool.get_sequence(uuid)
            # The None test stays the left operand: a row with no sequence
            # never reaches the completion predicate.
            if seq is None or _is_sequence_completed(seq):
                continue
            if host_capacity_due(
                int(seq.host_token_capacity), int(seq.current_context_length),
                kv_token_budget=int(seq.kv_token_budget),
                max_step_tokens=getattr(ctx.facts, "max_step_tokens", 1),
            ):
                return True
        return False

    def _host_capacity_due_all_ranks(self, ctx, batch: List[int], *,
        _is_sequence_completed: Callable[[object], bool],
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Collectively detect a re-entry row with no next-token runway.

        Metadata is owner-local during decode, so a local check cannot decide
        whether all ranks must enter the collective boundary planner.  This check
        runs only at decode entry and immediately after a boundary, never once per
        decode token.
        """
        local_due = self._host_capacity_due_local(
            ctx, batch, _is_sequence_completed=_is_sequence_completed,
        )
        if ctx.facts.world_size <= 1:
            return local_due
        from batchgen.worker.bounded_collective import (
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary host capacity", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        if probe is not None and str(ctx.facts.device).startswith("cuda"):
            if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                raise BoundedCollectiveShutdown("cohort shutdown before boundary host capacity")
        flag = torch.tensor(
            [1 if local_due else 0], dtype=torch.int32, device=ctx.facts.device
        )
        if probe is None:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        elif not bounded_all_reduce(flag, op=dist.ReduceOp.MAX, probe=probe):
            raise BoundedCollectiveShutdown("cohort shutdown during boundary host capacity")
        return bool(int(flag.item()))

    def _collective_prefill_host_capacity_ok(
        self, ctx,
        owner_requests: List[Tuple[str, int]],
        local_error: bool = False,
        kda_record_pages_per_sequence: int = 0,
        pool_segment_pages: int = 0,
    ) -> Tuple[bool, Optional[Dict[int, Tuple[int, int]]]]:
        """Check a fresh per-node host-KV snapshot before any mutation.

        Every rank reports its owner demand.  Only the node leader reports the
        shared allocator's free/total pages; summing demands across ranks and
        comparing against that one live snapshot prevents one rank from making a
        decision from stale local state.  The final MIN reduction makes the
        decision explicit even when a rank's stats call fails.

        Returns ``(ok, rows)``, where ``rows`` maps node id to the gathered
        ``(need, free)`` pair the reserve-time reclaim computes its deficit
        from. ``rows`` is ``None`` when the snapshot itself is unusable (a
        rank's stats call failed, a node reported no capacity at all, or two
        ranks of one node disagreed): a deficit derived from it would be
        meaningless, so the caller must not retry on it. Both verdicts are
        reduced, hence rank-uniform -- the retry branch is collective.

        Every collective stayed where it was: the all_gather of the per-rank
        reports and the MIN all_reduce of the decision sit in the same
        statement positions, under the same branches, as before the move. Both
        ``pool_segment_pages`` (resolved from the live prefill wave at
        transaction entry) and ``kda_record_pages_per_sequence`` arrive as
        plain integer values so KV never calls back into Prefill.
        """
        # Members' demands exclude their shared chains, but the pooled
        # segments themselves allocate one Host copy (mirrored per group, so
        # one count). Leaving them out over-admits the wave and the
        # allocation fails right after the preflight passed. Only the wave's
        # host-KV LEADER allocates segments, so only a rank with owner demand
        # reports them — at G>1 the followers reporting the same segments
        # would multiply the node demand by G and falsely reject the wave.
        local_need = prefill_owner_demand_pages(
            [int(tokens) for _, tokens in owner_requests],
            page_size=ctx.facts.page_size,
            pool_segment_pages=(
                int(pool_segment_pages) if owner_requests else 0
            ),
            # Each owned sequence also reserves its KDA record pages
            # in the same transaction, so the preflight must see them or the
            # allocation fails right after the preflight passed. The constant
            # arrives as a parameter from the worker wrapper: the engine reads
            # no new worker state.
            kda_record_pages_per_sequence=kda_record_pages_per_sequence,
        )
        node_id = ctx.facts.rank_ctx.node_id
        local_free = -1
        local_total = -1
        snapshot_error = 1 if local_error else 0
        host_view = ctx.host_view
        if host_view is None:
            host_view = getattr(
                ctx.core_engine,
                "host_paged_kv_worker_view",
                None,
            )
        if ctx.facts.local_rank == 0:
            try:
                stats = host_view.get_stats()
                local_free = int(stats.num_free_pages)
                local_total = int(stats.num_total_pages)
            except Exception:
                snapshot_error = 1
                logging.exception(
                    "Rank %s: host-KV prefill capacity snapshot failed", ctx.facts.rank
                )

        report = torch.tensor(
            [node_id, local_need, local_free, local_total, snapshot_error],
            dtype=torch.int64,
            device=ctx.facts.device,
        )
        if ctx.facts.world_size == 1:
            if snapshot_error:
                return False, None
            ok = 0 <= local_need <= local_free and local_need <= local_total
            return ok, {node_id: (local_need, local_free)}
        if not dist.is_initialized():
            raise RuntimeError(
                "distributed process group is required for host-KV prefill admission"
            )
        gathered = [torch.zeros_like(report) for _ in range(ctx.facts.world_size)]
        dist.all_gather(gathered, report)

        verdict = verdict_node_capacity(
            [
                NodeCapacityReport(
                    node_id=int(item[0].item()),
                    need=int(item[1].item()),
                    free=int(item[2].item()),
                    total=int(item[3].item()),
                    snapshot_error=int(item[4].item()),
                )
                for item in gathered
            ],
            want_rows=True,
        )

        decision = torch.tensor(
            [1 if verdict.ok else 0, 1 if verdict.rows_usable else 0],
            dtype=torch.int32, device=ctx.facts.device,
        )
        dist.all_reduce(decision, op=dist.ReduceOp.MIN)
        if not int(decision[1].item()):
            return bool(int(decision[0].item())), None
        # The reduced rows_usable is the MIN over ranks, so it is 1 only when
        # this rank's local verdict was usable and carries its rows.
        return bool(int(decision[0].item())), verdict.rows

    def _reclaim_host_prefix_pages_collective(
        self, ctx,
        page_target: Callable[[], int],
        *,
        reason: str,
        deadline_check=None,
        shutdown_probe=None,
    ) -> int:
        """Reclaim retained prefix pages on each node leader; all ranks align.

        The node leader evaluates ``page_target()`` (the Host pages this node is
        short) and releases up to that many cold retained prefix pages -- only
        pages with no live attachment and no pending load, so nothing a running
        row or an attached wave reads is touched. Every other rank of the node
        then retires the trajectory frontiers standing on the released pages.

        Collective discipline: every rank reaches every collective, a
        leader-side failure (including in ``page_target``) becomes a MAX-reduced
        flag, and no rank raises before that flag is reduced. ``reason`` names
        the caller in logs, the ``prefix_reclaim`` metric and errors. Returns
        the largest page count any leader reclaimed.
        """
        from batchgen.worker.bounded_collective import (
            bounded_all_gather_object,
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary KV reclaim_host_prefix_pages_collective", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        from batchgen.prefix_reuse.eviction import (
            EvictedPageRecorder,
            reclaim_prefix_pages_for_host_admission,
            retire_node_frontiers,
        )
        from batchgen.runtime.native_loader import core_engine
        node_id = ctx.facts.rank_ctx.node_id
        failure = 0
        local_frontier_hook = ctx.sched.trajectories.trajectory_frontier_eviction_hook()
        reclaimed_pages = EvictedPageRecorder(local_frontier_hook)
        if ctx.facts.local_rank == 0:
            try:
                target = int(page_target())
                if target:
                    released = reclaim_prefix_pages_for_host_admission(
                        core_engine_module=core_engine,
                        coordinator=ctx.prefix_coordinator,
                        worker_views_by_group=self._host_views_by_group(ctx),
                        group_id=0,
                        page_target=target,
                        max_scan_nodes=ctx.prefix_runtime.max_nodes,
                        frontier_hook=reclaimed_pages,
                    )
                    logging.info(
                        "[PREFIX_CACHE] %s reclaimed %s Host pages on node %s "
                        "(free=%s, target=%s)",
                        reason, released, node_id, self._get_host_kv_free_pages(ctx),
                        target,
                    )
                    if ctx.facts.prefix_cache_debug_stats:
                        emit_prefix_cache_metric_for_ctx(
                            ctx,
                            "prefix_reclaim",
                            reason=reason,
                            node=int(node_id),
                            page_target=int(target),
                            released_pages=int(released),
                            **prefix_host_resource_fields_for_ctx(ctx),
                        )
            except Exception:
                logging.exception("[PREFIX_CACHE] %s eviction failed", reason)
                failure = 1
        reclaimed_page_count = reclaimed_pages.page_count
        if ctx.facts.world_size > 1:
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
            failed = torch.tensor(
                [failure, reclaimed_page_count],
                dtype=torch.int64, device=ctx.facts.device,
            )
            if probe is None:
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            else:
                if not bounded_all_reduce(failed, op=dist.ReduceOp.MAX, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
            failure = int(failed[0].item())
            reclaimed_page_count = int(failed[1].item())
        if failure != 0:
            raise RuntimeError(f"prefix cache {reason} eviction failed on a worker")
        # The leader already retired its own frontiers inside the release. Any
        # other rank of the node may own frontier records standing on the
        # reclaimed pages (G=1, or several serve groups per node), so every rank
        # runs its own hook on its node's reclaimed map.
        if ctx.facts.world_size > 1 and reclaimed_page_count != 0:
            frontier_failure = 0
            gathered_reclaims = [None] * ctx.facts.world_size
            if probe is None:
                dist.all_gather_object(
                    gathered_reclaims,
                    (
                        node_id,
                        reclaimed_pages.pages_by_group
                        if ctx.facts.local_rank == 0 else None,
                    ),
                )
            else:
                completed, gathered_reclaims = bounded_all_gather_object((
                    node_id,
                    reclaimed_pages.pages_by_group
                    if ctx.facts.local_rank == 0 else None,
                ), world_size=ctx.facts.world_size, device=ctx.facts.device, probe=probe)
                if not completed:
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
            if ctx.facts.local_rank != 0:
                try:
                    retire_node_frontiers(
                        gathered=gathered_reclaims,
                        node_id=node_id,
                        frontier_hook=local_frontier_hook,
                    )
                except Exception:
                    logging.exception(
                        "[PREFIX_CACHE] frontier retirement after %s reclaim "
                        "failed", reason,
                    )
                    frontier_failure = 1
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
            retired = torch.tensor(
                [frontier_failure], dtype=torch.int64, device=ctx.facts.device
            )
            if probe is None:
                dist.all_reduce(retired, op=dist.ReduceOp.MAX)
            else:
                if not bounded_all_reduce(retired, op=dist.ReduceOp.MAX, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
            if int(retired.item()) != 0:
                raise RuntimeError(
                    f"trajectory frontier retirement after {reason} reclaim "
                    "failed on a worker"
                )
        return reclaimed_page_count

    def _retry_prefill_host_capacity_after_reclaim(
        self, ctx,
        owner_requests: List[Tuple[str, int]],
        capacity_rows: Dict[int, Tuple[int, int]],
        kda_record_pages_per_sequence: int = 0,
        pool_segment_pages: int = 0,
    ) -> bool:
        """Reclaim this node's host-page deficit once, then re-check capacity.

        Exactly one attempt: a wave sized against free + reclaimable pages can
        be short only by what is retained, and this releases it. A second
        shortfall is a real capacity change (a concurrent decode grew, a peer
        node is the short one and has nothing cold left), which the caller
        rejects exactly as before.

        Safe by construction: the wave's prefix attachments are already held,
        so every prefix this wave HIT is pinned and ``NodeIsProtectedLocked``
        keeps it -- only cold retained pages go, which is precisely the supply
        the admission budget counted.

        Collective discipline is ``_reclaim_host_prefix_pages_collective``'s:
        every rank reaches every collective, and the deficit is computed on the
        leader inside its MAX-reduced failure flag.

        Both halves are sibling engine operations now, called with THIS
        context instead of through the worker, so the reclaim and the second
        capacity collective run in the same two statement positions as before.
        The two values the vote's own delegator resolved travel by value with
        the call, so the re-check charges the same KDA record pages and the
        same pooled-segment pages the first vote charged.
        """
        node_id = node_of_rank(ctx.facts.rank, ctx.facts.local_world_size)
        self._reclaim_host_prefix_pages_collective(
            ctx,
            lambda: prefill_host_reserve_page_deficit(capacity_rows, node_id),
            reason="host_reserve",
        )
        capacity_ok, _ = self._collective_prefill_host_capacity_ok(
            ctx, owner_requests,
            kda_record_pages_per_sequence=kda_record_pages_per_sequence,
            pool_segment_pages=pool_segment_pages,
        )
        return capacity_ok

    def _reclaim_host_prefix_pages_for_growth(
        self, ctx,
        growth_entries: List[Tuple[str, int, object]],
        worker_view: Optional[object],
        *,
        deadline_check=None,
        shutdown_probe=None,
    ) -> int:
        """Release the retained prefix pages this boundary's growth plan counted.

        The rank-0 growth plan covers each node's growth debt with free pages,
        completed/evicted releases and the node's reclaimable retained prefix
        pages. After every rank has released (the caller's barrier), the node
        leader reads the physical free count and reclaims exactly the part of
        this node's growth the free pages do not cover:
        ``max(0, node_growth_pages - free_after_releases)``. A shortfall the
        reclaim cannot close is left to the fresh collective preflight, which
        fails loud. ``growth_entries`` is the broadcast ``(uuid, pages, seq)``
        list, identical on every rank.
        """
        node_id = node_of_rank(ctx.facts.rank, ctx.facts.local_world_size)
        group_size = ctx.facts.attn_tp_size

        def node_growth_deficit() -> int:
            from batchgen.distributed.decode_dp_group import host_kv_owner_rank

            node_growth_pages = 0
            for uuid, growth_pages, seq in growth_entries:
                if seq is None:
                    raise RuntimeError(f"growth sequence {uuid} is not in global_batch")
                if group_size > 1:
                    if seq.decode_dp_group is None:
                        raise RuntimeError(
                            f"growth sequence {uuid} has no decode_dp_group for "
                            f"attn_tp_size={group_size}"
                        )
                    owner = host_kv_owner_rank(seq.decode_dp_group, group_size)
                else:
                    owner = seq.assigned_rank
                if node_of_rank(int(owner), ctx.facts.local_world_size) == node_id:
                    node_growth_pages += int(growth_pages)
            if node_growth_pages == 0:
                return 0
            if worker_view is None:
                raise RuntimeError("host-KV worker view is unavailable")
            free_after_releases = int(worker_view.get_stats().num_free_pages)
            return max(0, node_growth_pages - free_after_releases)

        return self._reclaim_host_prefix_pages_collective(
            ctx, node_growth_deficit, reason="host_growth",
            deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )

    def _collective_host_kv_growth_capacity_ok(
        self, ctx,
        host_grow_requests: List[Tuple[int, int]],
        worker_view: Optional[object] = None,
        *,
        deadline_check=None,
        shutdown_probe=None,
    ) -> bool:
        """Preflight one boundary's shared host-KV growth transaction.

        The boundary planner runs from a gathered snapshot taken before completed
        and evicted rows release their pages.  That snapshot is intentionally
        pure, but it cannot prove that the shared allocator still has the pages
        when Phase 4.C executes.  Every rank therefore reports its owner demand;
        only one rank per node reports the node-shared allocator's fresh free/total
        counts.  The all-rank MIN makes the decision identical before any view is
        mutated.

        The second all-rank consensus is performed by the caller after the local
        allocator call.  A post-preflight allocator failure is fatal: the native
        worker-view API has no page-level rollback for a successful peer, and
        continuing would make scalar metadata and shared page tables disagree.
        """
        from batchgen.worker.bounded_collective import (
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary KV collective_host_kv_growth_capacity_ok", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        local_need = sum(int(pages) for _, pages in host_grow_requests)
        node_id = ctx.facts.rank_ctx.node_id
        local_free = -1
        local_total = -1
        snapshot_error = 0
        if worker_view is None:
            worker_view = ctx.host_view
        if worker_view is None:
            worker_view = getattr(ctx.core_engine, "host_paged_kv_worker_view", None)
        # The host region is shared by all ranks on a node.  Use the local
        # representative for the snapshot, matching _gather_host_kv_stats_by_node
        # and _collective_prefill_host_capacity_ok.
        if ctx.facts.local_rank == 0:
            try:
                if worker_view is None:
                    raise RuntimeError("host-KV worker view is unavailable")
                stats = worker_view.get_stats()
                local_free = int(stats.num_free_pages)
                local_total = int(stats.num_total_pages)
            except Exception:
                snapshot_error = 1
                logging.exception(
                    "Rank %s: host-KV boundary growth snapshot failed", ctx.facts.rank
                )

        if ctx.facts.world_size == 1:
            if snapshot_error:
                return False
            return 0 <= local_need <= local_free and local_need <= local_total
        if not dist.is_initialized():
            raise RuntimeError(
                "distributed process group is required for host-KV growth preflight"
            )
        _gloo_fn = globals().get("_get_kv_preflight_gloo_group")
        gloo_group = (
            _gloo_fn(ctx.facts.world_size)
            if probe is None and _gloo_fn is not None
            else None
        )
        if gloo_group is not None:
            report = torch.tensor(
                [node_id, local_need, local_free, local_total, snapshot_error],
                dtype=torch.int64,
            )
            gathered = [torch.zeros_like(report) for _ in range(ctx.facts.world_size)]
            dist.all_gather(gathered, report, group=gloo_group)
        else:
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
            report = torch.tensor(
                [node_id, local_need, local_free, local_total, snapshot_error],
                dtype=torch.int64,
                device=ctx.facts.device,
            )
            gathered = [torch.zeros_like(report) for _ in range(ctx.facts.world_size)]
            if probe is None:
                dist.all_gather(gathered, report)
            else:
                if not bounded_all_gather(gathered, report, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")

        verdict = verdict_node_capacity(
            [
                NodeCapacityReport(
                    node_id=int(item[0].item()),
                    need=int(item[1].item()),
                    free=int(item[2].item()),
                    total=int(item[3].item()),
                    snapshot_error=int(item[4].item()),
                )
                for item in gathered
            ],
            want_rows=False,
        )

        if gloo_group is not None:
            decision = torch.tensor(
                [1 if verdict.ok else 0], dtype=torch.int32
            )
            dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=gloo_group)
        else:
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
            decision = torch.tensor(
                [1 if verdict.ok else 0], dtype=torch.int32, device=ctx.facts.device
            )
            if probe is None:
                dist.all_reduce(decision, op=dist.ReduceOp.MIN)
            else:
                if not bounded_all_reduce(decision, op=dist.ReduceOp.MIN, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
        return bool(int(decision.item()))

    # ---- GPU KV page allocation and release --------------------------------

    def _collective_gpu_kv_allocation_preflight(
        self, ctx, required_pages: int, free_pages: int,
        *,
        invariant_error: Optional[str] = None,
        deadline_check=None,
        shutdown_probe=None,
    ) -> bool:
        """MIN vote: all ranks approve (1), refuse (0), or abort together (-1)."""
        from batchgen.worker.bounded_collective import (
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary KV collective_gpu_kv_allocation_preflight", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        if required_pages < 0 or free_pages < 0:
            invariant_error = f"invalid GPU KV counts: required={required_pages}, free={free_pages}"
        local_can_allocate = -1 if invariant_error else int(required_pages <= free_pages)
        if ctx.facts.world_size == 1:
            if invariant_error:
                raise RuntimeError(f"[SCHED_INVARIANT] {invariant_error}")
            return bool(local_can_allocate)
        if not dist.is_initialized():
            raise RuntimeError(
                "distributed process group is required for GPU-KV allocation preflight"
            )
        _gloo_fn = globals().get("_get_kv_preflight_gloo_group")
        gloo_group = (
            _gloo_fn(ctx.facts.world_size)
            if _gloo_fn is not None
            else None
        )
        if gloo_group is not None:
            can_allocate = torch.tensor([local_can_allocate], dtype=torch.int32)
            if probe is None:
                dist.all_reduce(can_allocate, op=dist.ReduceOp.MIN, group=gloo_group)
            elif not bounded_all_reduce(
                can_allocate, op=dist.ReduceOp.MIN, probe=probe, group=gloo_group,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
        else:
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary KV staging")
            can_allocate = torch.tensor(
                [local_can_allocate], dtype=torch.int32, device=ctx.facts.device
            )
            if probe is None:
                dist.all_reduce(can_allocate, op=dist.ReduceOp.MIN)
            else:
                if not bounded_all_reduce(can_allocate, op=dist.ReduceOp.MIN, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary KV collective")
        verdict = int(can_allocate.item())
        if verdict < 0:
            reason = invariant_error or "a peer reported an invalid GPU KV allocation"
            raise RuntimeError(f"[SCHED_INVARIANT] {reason}")
        return bool(verdict)

    def _allocate_gpu_kv_for_decode(
        self, ctx,
        local_sequence_ids: List[int],
        load_from_host: bool = True,
        collective_preflight: bool = False,
        load_metrics=None,
    ) -> bool:
        """
        Allocate exact initial/resume GPU KV pages for the next decode write.

        Returns:
            True if allocation succeeded, False otherwise.
        """
        manager = ctx.gpu_kv
        if manager is None:
            if collective_preflight:
                return self._collective_gpu_kv_allocation_preflight(ctx, 0, 0)
            return False
        if not manager.is_initialized:
            if collective_preflight:
                return self._collective_gpu_kv_allocation_preflight(ctx, 0, 0)
            return False
        if not local_sequence_ids:
            if collective_preflight:
                return self._collective_gpu_kv_allocation_preflight(
                    ctx, 0, manager.free_page_count_fast()
                )
            return True

        global_ids = IndexManager.local_indices_to_global_seq_ids(
            IndexLookupRequest(
                rank=ctx.facts.rank,
                local_to_uuid=ctx.sched.seq_table.local_to_uuid,
                uuid_to_local=ctx.sched.seq_table.uuid_to_local,
                global_batch=ctx.sched.pool,
            ),
            local_sequence_ids,
        )

        pages_per_seq = []
        total_pages = 0
        ownership = getattr(manager, "kv_ownership", None)
        ownership_rank = getattr(manager, "kv_ownership_rank", None) or 0

        # DIAGNOSTIC: Log allocation details for KV corruption investigation (debug-only / opt-in)
        alloc_details = []
        for local_idx in local_sequence_ids:
            uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
            seq = ctx.sched.pool.get_sequence(uuid)
            pages = seq.get_gpu_pages_for_initial_load(
                max_step_tokens=ctx.facts.max_step_tokens,
                crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
            )
            pages_per_seq.append(pages * ctx.facts.page_size)  # tokens for API
            total_pages += pages_on_rank(
                pages, ctx.facts.page_size, ownership, ownership_rank
            )
        
            # Track details for resuming sequences (decoded_length > 0)
            if seq.decoded_length > 0:
                alloc_details.append({
                    'uuid': uuid[:8],
                    'global_idx': seq.global_idx,
                    'decoded_length': seq.decoded_length,
                    'current_context_length': seq.current_context_length,
                    'pages_allocating': pages,
                    'had_initial_gpu_reservation': seq.had_initial_gpu_reservation,
                })
    
        if alloc_details and BATCHGEN_CB_DEBUG and BATCHGEN_ENABLE_CRITICAL_DIAGS:
            logging.debug(
                f"Rank {ctx.facts.rank}: _allocate_gpu_kv_for_decode: Allocating GPU KV for {len(alloc_details)} RESUMING sequences. First 5: {alloc_details[:5]}"
            )

        free_pages = manager.free_page_count_fast()
        # With prefix sharing the physical demand is lower than the logical
        # page sum: a Host page already mapped (or repeated in this batch)
        # costs nothing. The preview runs the allocator's own validation, so
        # a demand it accepts cannot fail validation at allocation time.
        try:
            page_keys = self._host_identity_page_keys(
                ctx, manager, global_ids, pages_per_seq
            )
            demand_pages = (
                total_pages
                if page_keys is None
                else manager.count_new_shared_pages(
                    global_ids, pages_per_seq, page_keys
                )
            )
        except Exception:
            if collective_preflight:
                # The failed rank still joins the collective so peers cannot
                # advance into allocation while this rank raises.
                self._collective_gpu_kv_allocation_preflight(ctx, 1, 0)
            raise
        if collective_preflight:
            if not self._collective_gpu_kv_allocation_preflight(
                ctx, demand_pages, free_pages
            ):
                logging.warning(
                    f"Rank {ctx.facts.rank}: collective GPU KV allocation preflight failed "
                    f"(need {demand_pages} of {total_pages} logical, "
                    f"local free {free_pages})"
                )
                return False
        elif demand_pages > free_pages:
            logging.error(
                f"Rank {ctx.facts.rank}: Cannot allocate GPU KV - need {total_pages} pages, "
                f"only {free_pages} free"
            )
            # Don't set gpu_pages_allocated since we're failing
            return False
    
        try:
            self._allocate_gpu_pages_with_host_identity(
                ctx, manager, global_ids, pages_per_seq
            )
        except RuntimeError as exc:
            if "Insufficient free pages" not in str(exc):
                raise
            logging.error(
                "Rank %s cannot allocate shared GPU KV pages: %s",
                ctx.facts.rank,
                exc,
            )
            return False

        # Now safe to update tracking.
        for local_idx in local_sequence_ids:
            uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
            seq = ctx.sched.pool.get_sequence(uuid)
            seq.grant_gpu_pages(
                seq.get_gpu_pages_for_initial_load(
                    max_step_tokens=ctx.facts.max_step_tokens,
                    crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                ), initial=True
            )
    
        manager.rebuild_page_table(global_ids)

        if load_from_host:
            options = {} if load_metrics is None else {"metrics": load_metrics}
            self._load_host_kv_to_gpu(ctx, manager, global_ids, **options)
    
        # Track in set
        for local_idx in local_sequence_ids:
            uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
            ctx.gpu_resident.mark_resident(uuid)
    
        # Rebuild page table with ALL active sequences
        all_active_global_ids = []
        for uuid in ctx.gpu_resident:
            if uuid in ctx.sched.seq_table.uuid_to_local:
                seq = ctx.sched.pool.get_sequence(uuid)
                all_active_global_ids.append(seq.global_idx)
        all_active_global_ids.sort()
    
        if all_active_global_ids:
            manager.rebuild_page_table(all_active_global_ids)

        # DIAGNOSTIC: Log page table order after allocation for debugging order mismatch (debug-only / opt-in)
        if manager and manager._gpu_page_table_manager and BATCHGEN_CB_DEBUG and BATCHGEN_ENABLE_CRITICAL_DIAGS:
            final_slot_order = list(manager._gpu_page_table_manager.slot_to_seq_id) if manager._gpu_page_table_manager.slot_to_seq_id else []
            logging.debug(
                f"Rank {ctx.facts.rank}: _allocate_gpu_kv_for_decode finished. "
                f"input_global_ids={global_ids[:5]}{'...' if len(global_ids) > 5 else ''} (len={len(global_ids)}), "
                f"all_active_sorted={all_active_global_ids[:5]}{'...' if len(all_active_global_ids) > 5 else ''} (len={len(all_active_global_ids)}), "
                f"final_slot_to_seq_id={final_slot_order[:5]}{'...' if len(final_slot_order) > 5 else ''} (len={len(final_slot_order)})"
            )

        logging.debug(
            f"Rank {ctx.facts.rank}: Allocated GPU KV for {len(global_ids)} sequences"
        )
        return True

    def _extend_gpu_kv_allocation(self, ctx, pages_by_uuid: Dict[str, int]) -> bool:
        """Apply the exact local grants, with mandatory writes taking priority."""
        manager = ctx.gpu_kv
        if manager is None:
            return False

        grants = []
        for uuid, pages in pages_by_uuid.items():
            if uuid not in ctx.sched.seq_table.uuid_to_local:
                raise ValueError(f"GPU extension for non-local row {uuid}")
            seq = ctx.sched.pool.get_sequence(uuid)
            mandatory = seq.get_additional_gpu_pages_needed(
                max_step_tokens=ctx.facts.max_step_tokens,
                crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
            )
            if type(pages) is not int or pages < max(1, mandatory):
                raise ValueError(f"invalid GPU extension for {uuid}: {pages}, need {mandatory}")
            total = seq.gpu_pages_allocated + pages
            if (total - 1) * ctx.facts.page_size >= seq.kv_token_budget:
                raise ValueError(f"GPU extension for {uuid} exceeds its token budget")
            unused = seq.get_reclaimable_gpu_pages(
                max_step_tokens=ctx.facts.max_step_tokens,
                crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
            )
            grants.append((seq, total, pages, unused + pages - mandatory))

        ownership = getattr(manager, "kv_ownership", None)
        ownership_rank = getattr(manager, "kv_ownership_rank", None) or 0
        total_additional = sum(
            local_page_delta(
                seq.gpu_pages_allocated,
                total,
                ctx.facts.page_size,
                ownership,
                ownership_rank,
            )
            for seq, total, _, _ in grants
        )
        free_pages = manager.free_page_count_fast()
        if total_additional > free_pages:
            logging.warning(
                f"Rank {ctx.facts.rank}: Insufficient GPU pages for extension: "
                f"need {total_additional}, have {free_pages}"
            )
            return False

        if len(grants) > 1 and hasattr(manager, "extend_pages_for_sequences"):
            try:
                added_list = manager.extend_pages_for_sequences(
                    [seq.global_idx for seq, _, _, _ in grants],
                    [total * ctx.facts.page_size for _, total, _, _ in grants],
                )
            except RuntimeError:
                logging.exception("Rank %s: GPU allocator rejected extension", ctx.facts.rank)
                return False
            for (seq, total, pages, lookahead), added in zip(grants, added_list):
                expected = (
                    local_page_delta(
                        seq.gpu_pages_allocated,
                        total,
                        ctx.facts.page_size,
                        ownership,
                        ownership_rank,
                    )
                    if ownership is not None
                    else pages
                )
                if added != expected:
                    raise RuntimeError(f"GPU allocator added {added} pages, expected {expected}")
                seq.grant_gpu_pages(total, initial=False)
                seq.record_gpu_lookahead(lookahead)
        else:
            for seq, total, pages, lookahead in grants:
                try:
                    added = manager.extend_pages_for_sequence(
                        seq.global_idx, total * ctx.facts.page_size
                    )
                except RuntimeError:
                    # The caller coordinates ON_HOLD after an allocator refusal.
                    logging.exception("Rank %s: GPU allocator rejected extension", ctx.facts.rank)
                    return False
                expected = (
                    local_page_delta(
                        seq.gpu_pages_allocated,
                        total,
                        ctx.facts.page_size,
                        ownership,
                        ownership_rank,
                    )
                    if ownership is not None
                    else pages
                )
                if added != expected:
                    raise RuntimeError(f"GPU allocator added {added} pages, expected {expected}")
                seq.grant_gpu_pages(total, initial=False)
                seq.record_gpu_lookahead(lookahead)

        return True

    def _shared_page_identity_sources(self, ctx, manager):
        """The pools whose GPU pages can be deduplicated by Host page id.

        Returns one ``(pool name, GPU manager, Host worker view)`` triple per
        pool, or ``None`` when shared-page identity does not apply at all.
        ``None`` is the single condition behind BOTH the allocator and the
        decode admission credit: plain allocation gives every row its own
        physical copy, so a credit there would charge for a copy that was
        really made.

        A dual-pool sparse attention model runs TWO pools -- primary MLA
        latent KV and auxiliary indexer KV -- backed by two separate Host KV
        regions. Each pool therefore gets its own Host worker view, which is
        its own key space; group 0 is the MLA region and group 1 the indexer
        region (``DualHostKVCoordinator.views_by_group``), matching
        primary/auxiliary on the GPU side.
        """
        if manager is None or not ctx.facts.enable_prefix_cache:
            return None
        if getattr(manager, "kv_ownership", None) is not None:
            return None

        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        if isinstance(manager, DualKVCacheCoordinator):
            host_view = ctx.host_view
            if not isinstance(host_view, DualHostKVCoordinator):
                return None
            views = host_view.views_by_group()
            primary_view = views.get(0)
            auxiliary_view = views.get(1)
            if primary_view is None or auxiliary_view is None:
                return None
            return (
                ("primary", manager.primary, primary_view),
                ("auxiliary", manager.auxiliary, auxiliary_view),
            )
        worker_view = getattr(
            ctx.core_engine, "host_paged_kv_worker_view", None
        )
        if worker_view is None:
            return None
        return (("primary", manager, worker_view),)

    def _host_identity_page_keys(
        self, ctx,
        manager,
        global_sequence_ids: Sequence[int],
        sequence_tokens: Sequence[int],
    ):
        """The page-key argument for ``manager``'s keyed allocation, or ``None``.

        One manager: a list of Host page id rows, one row per sequence, in
        logical page order -- equal ids mean one physical GPU page.

        A DSA dual coordinator: ``DualPoolPageKeys``, which carries that same
        row list ONCE PER POOL. The two pools are separate Host KV regions, so
        a Host page id identifies content only inside its own region and the
        two key spaces must never be crossed; each pool deduplicates on its
        own ids.

        ``None`` means shared-page identity does not apply (prefix cache off,
        or the Host views that define the identity are not bound) and plain
        allocation is used.
        """
        sources = self._shared_page_identity_sources(ctx, manager)
        if sources is None:
            return None

        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
            DualPoolPageKeys,
        )

        rows_by_pool: Dict[str, List[List[int]]] = {}
        for pool_name, pool_manager, worker_view in sources:
            rows_by_pool[pool_name] = self._pool_host_identity_page_keys(
                ctx,
                pool_name,
                pool_manager,
                worker_view,
                global_sequence_ids,
                sequence_tokens,
            )
        if isinstance(manager, DualKVCacheCoordinator):
            return DualPoolPageKeys.from_rows(
                rows_by_pool["primary"], rows_by_pool["auxiliary"]
            )
        return rows_by_pool["primary"]

    def _pool_host_identity_page_keys(
        self, ctx,
        pool_name: str,
        pool_manager,
        worker_view,
        global_sequence_ids: Sequence[int],
        sequence_tokens: Sequence[int],
    ) -> List[List[int]]:
        """One pool's Host page ids behind each sequence's GPU reservation."""
        host_tables = worker_view.build_page_table(global_sequence_ids)
        page_size = int(pool_manager.config.page_size_tokens)
        page_keys: List[List[int]] = []
        for sequence_id, tokens, host_pages in zip(
            global_sequence_ids, sequence_tokens, host_tables
        ):
            required = math.ceil(int(tokens) / page_size)
            if len(host_pages) < required:
                raise RuntimeError(
                    f"Host page table ({pool_name} pool) is shorter than GPU "
                    f"reservation: sequence={sequence_id}, "
                    f"host_pages={len(host_pages)}, required={required}"
                )
            if isinstance(host_pages, list) and (
                not host_pages or type(host_pages[0]) is int
            ):
                page_keys.append(host_pages[:required])
            else:
                page_keys.append(list(map(int, host_pages[:required])))
        self._assert_private_writable_page_keys(
            ctx, pool_name, pool_manager, global_sequence_ids, page_keys, page_size
        )
        return page_keys

    def _assert_private_writable_page_keys(
        self, ctx,
        pool_name: str,
        pool_manager,
        global_sequence_ids: Sequence[int],
        page_keys: Sequence[Sequence[int]],
        page_size: int,
    ) -> None:
        """Fail loud if a page the row will WRITE carries a shared key.

        Sharing a physical page is safe only for a committed prefix, which is
        immutable and page aligned. Everything from the row's write head on is
        its private tail: decode writes the new token at position
        ``current_context_length`` (``update_layer_decode_new_token``), i.e.
        into logical page ``current_context_length // page_size``, and every
        later page of the reservation is future tail. Those pages come from
        the row's OWN Host reservation, so their Host page ids -- the keys --
        are private by construction; this states that invariant as a check
        instead of trusting it, because a shared key here would let two rows
        write one physical page.
        """
        write_heads: List[int] = []
        for sequence_id in global_sequence_ids:
            sequence = ctx.sched.pool.get_sequence_by_global_idx(
                int(sequence_id)
            )
            if sequence is None:
                raise RuntimeError(
                    "shared GPU page identity needs the row's context length: "
                    f"global sequence {sequence_id} is not in the batch"
                )
            write_heads.append(
                int(sequence.current_context_length) // int(page_size)
            )
        from itertools import islice

        writable_keys: set[int] = set()
        dup_writable_keys: set[int] = set()
        for sequence_id, row, write_head in zip(
            global_sequence_ids, page_keys, write_heads
        ):
            start = max(0, write_head)
            for index in range(start, len(row)):
                key = row[index]
                if pool_manager.is_shared_page_key_mapped(key):
                    raise RuntimeError(
                        f"{pool_name} GPU pool: sequence {sequence_id} would "
                        f"share writable logical page {index} (write head "
                        f"{write_head}); only a committed prefix page may be "
                        "shared"
                    )
                if key in writable_keys:
                    dup_writable_keys.add(key)
                else:
                    writable_keys.add(key)

        if not writable_keys:
            return

        colliding_keys = set(dup_writable_keys)
        for row, write_head in zip(page_keys, write_heads):
            prefix_len = max(0, write_head)
            if prefix_len > 0 and not writable_keys.isdisjoint(
                islice(row, prefix_len)
            ):
                for key in islice(row, prefix_len):
                    if key in writable_keys:
                        colliding_keys.add(key)

        if colliding_keys:
            for sequence_id, row, write_head in zip(
                global_sequence_ids, page_keys, write_heads
            ):
                for index in range(max(0, write_head), len(row)):
                    if row[index] in colliding_keys:
                        raise RuntimeError(
                            f"{pool_name} GPU pool: sequence {sequence_id} would "
                            f"share writable logical page {index} (write head "
                            f"{write_head}); only a committed prefix page may be "
                            "shared"
                        )

    def _allocate_gpu_pages_with_host_identity(
        self, ctx,
        manager,
        global_sequence_ids: Sequence[int],
        sequence_tokens: Sequence[int],
    ):
        """Share GPU pages when sequences reference the same Host page ids."""

        page_keys = self._host_identity_page_keys(
            ctx, manager, global_sequence_ids, sequence_tokens
        )
        if page_keys is None:
            return manager.allocate_pages_for_sequences(
                global_sequence_ids, sequence_tokens
            )
        allocations = manager.allocate_pages_for_sequences_with_page_keys(
            global_sequence_ids,
            sequence_tokens,
            page_keys,
        )
        if ctx.facts.prefix_cache_debug_stats:
            from batchgen.kv_cache.dual_kv_cache_coordinator import (
                DualPoolPageKeys,
            )

            sharing = manager.get_prefix_gpu_share_stats()
            new_physical_pages = {
                int(page)
                for row in allocations.values()
                for page in row
            }
            # Both pools request the same logical page count per row, so the
            # primary rows describe the request for either shape.
            primary_rows = (
                page_keys.primary
                if isinstance(page_keys, DualPoolPageKeys)
                else page_keys
            )
            emit_prefix_cache_metric_for_ctx(
                ctx,
                "prefix_gpu_share",
                sequences=len(global_sequence_ids),
                requested_logical_pages=sum(len(row) for row in primary_rows),
                new_physical_pages=len(new_physical_pages),
                logical_page_references=sharing.logical_page_references,
                physical_pages=sharing.physical_pages,
                keyed_physical_pages=sharing.keyed_physical_pages,
                multi_referenced_pages=sharing.multi_referenced_pages,
                reused_logical_references=sharing.reused_logical_references,
            )
        return allocations

    def _release_gpu_kv_pages(self, ctx, local_sequence_ids: List[int]) -> None:
        """Return GPU KV pages associated with the provided local sequence ids."""
        manager = ctx.gpu_kv
        if manager is None or not local_sequence_ids:
            return
    
        global_sequence_ids = IndexManager.local_indices_to_global_seq_ids(
            IndexLookupRequest(
                rank=ctx.facts.rank,
                local_to_uuid=ctx.sched.seq_table.local_to_uuid,
                uuid_to_local=ctx.sched.seq_table.uuid_to_local,
                global_batch=ctx.sched.pool,
            ),
            local_sequence_ids,
        )
    
        if not global_sequence_ids:
            return
    
        # All call sites now intersect `my_completed` with `_sequences_with_gpu_kv`
        # before reaching here, so a KeyError from the manager indicates a real
        # bookkeeping bug (the source-of-truth set drifted from the manager's
        # state). Surface it loudly instead of swallowing.
        manager.free_pages_for_sequences(global_sequence_ids)
        # NOTE: No sync needed - page deallocation is synchronous to the allocator
        logging.debug(
            f"Rank {ctx.facts.rank} Released GPU KV pages for global_idx: {global_sequence_ids}"
        )

        self._release_kda_state_slots(ctx, global_sequence_ids)

        # FIX Bug 2: Remove from tracking set and reset gpu_pages_allocated
        for local_idx in local_sequence_ids:
            uuid = ctx.sched.seq_table.local_to_uuid.get(local_idx)
            if uuid:
                ctx.gpu_resident.drop(uuid)
                seq = ctx.sched.pool.get_sequence(uuid)
                if seq is not None:
                    seq.release_gpu_pages()

    def _release_kda_state_slots(self, ctx, global_sequence_ids: List[int]) -> None:
        """Release linear-attention KDA state independently of paged GPU KV."""
        ctx.sched.trajectories.free_kda_sequences(global_sequence_ids)

    def _release_completed_trajectory_slot(self, ctx, trajectory_slot) -> None:
        """Free a completed sequence's trajectory reservation."""
        # Free the complete trajectory reservation on every rank. This is the
        # only token-storage release point; multi-turn re-entry keeps the slot.
        if trajectory_slot is not None:
            ctx.sched.trajectories.trajectory_book.release(trajectory_slot)

    def _release_completed_slot_index(self, ctx, seq, uuid: str, query_book) -> None:
        """Free a completed sequence's buffer slot and local index."""
        seq.release_buffer_slot()

        # Free local index mapping.
        # DIAGNOSTIC: log the pop on the owning rank so we can correlate
        # stray pops with downstream "Missing UUID" errors.
        local_idx = release_query_book_slot(
            uuid,
            query_book=query_book,
            table=ctx.sched.seq_table,
        )
        if local_idx is not None:
            if seq.assigned_rank == ctx.facts.rank:
                logging.debug(
                    f"Rank {ctx.facts.rank}: [LOCALMAP-POP] _report_completion popped "
                    f"{uuid[:8]} (local_idx={local_idx}, status={seq.status.name})"
                )

    # ---- Decode KV append to host ------------------------------------------

    def config_decoding_for_batch(
        self,
        decode_uuids: List[str],
        local_decode_indices: List[int],
        *,
        live_phase_key: Any,
        parallel_manager: Any,
        global_batch: Any,
        rank: int,
        world_size: int,
        torch_device: Any,
        model: Any,
        gpu_paged_kv_cache_manager: Any,
        local_to_uuid_map: Dict[int, str],
        sequences_with_gpu_kv: Any,
        cb_debug: bool,
        ctx: DecodePhaseContext,
        load_metrics=None,
    ) -> None:
        """Configure decoding for a batch: repair context lengths, validate, allocate GPU KV."""
        from batchgen.contracts.phase_lifecycle import AdmitContext

        start_time = time.perf_counter()
        if live_phase_key is None or live_phase_key.phase != "decode":
            raise RuntimeError("decode admission requires a live decode phase")
        parallel_manager.admit(
            live_phase_key,
            AdmitContext(
                uuids=list(decode_uuids),
                local_indices=list(local_decode_indices),
            ),
        )

        # Repair current_context_length for ALL sequences BEFORE any validation or
        # diagnostics that read current_context_length (prevents stale ctx_len=0
        # across decode->prefill->decode transitions and migrations).
        ctx_len_repaired_count = 0
        for uuid in decode_uuids:
            seq = global_batch.get_sequence(uuid)
            if seq is None:
                continue
            expected_ctx = seq.original_prompt_length + seq.decoded_length
            if seq.current_context_length != expected_ctx:
                old_ctx = seq.current_context_length
                seq.log_event(
                    SeqEvent.CTX_REPAIR,
                    rank,
                    f"config_decode old={old_ctx}, new={expected_ctx}",
                )
                seq.repair_context_identity()
                ctx_len_repaired_count += 1
                if old_ctx == 0 or abs(old_ctx - expected_ctx) > 100:
                    logging.warning(
                        f"Rank {rank}: Repaired {uuid[:8]} gid={seq.global_idx}: "
                        f"ctx_len {old_ctx} → {expected_ctx} "
                        f"(prompt={seq.prompt_length}, decoded={seq.decoded_length})"
                    )

        if ctx_len_repaired_count > 0:
            logging.info(
                f"Rank {rank}: Repaired current_context_length for "
                f"{ctx_len_repaired_count}/{len(decode_uuids)} sequences"
            )

        for uuid in decode_uuids:
            seq = global_batch.get_sequence(uuid)
            if seq is None:
                raise RuntimeError(
                    f"Rank {rank}: decode uuid {uuid[:8]} missing at _config_decoding_for_batch entry"
                )
            seq.validate_metadata(f"rank {rank} _config_decoding_for_batch/entry")

        # Verify decode_uuids consistency across all ranks
        local_uuid_count = torch.tensor([len(decode_uuids)], dtype=torch.int64, device=torch_device)
        all_uuid_counts = [torch.zeros_like(local_uuid_count) for _ in range(world_size)]
        dist.all_gather(all_uuid_counts, local_uuid_count)
        uuid_counts = [int(t.item()) for t in all_uuid_counts]

        if len(set(uuid_counts)) > 1:
            logging.error(
                f"Rank {rank}: CRITICAL - decode_uuids count mismatch at "
                f"_config_decoding_for_batch entry! Counts: {uuid_counts}."
            )

        resuming_seqs = []
        fresh_seqs = []
        for uuid in decode_uuids:
            seq = global_batch.get_sequence(uuid)
            seq_info = {
                "uuid": seq.uuid[:8],
                "global_idx": seq.global_idx,
                "status": seq.status.name,
                "decoded_length": seq.decoded_length,
                "current_context_length": seq.current_context_length,
                "gpu_pages_allocated": seq.gpu_pages_allocated,
                "had_initial_gpu_reservation": seq.had_initial_gpu_reservation,
            }
            if seq.decoded_length > 0:
                resuming_seqs.append(seq_info)
            else:
                fresh_seqs.append(seq_info)

        if resuming_seqs and cb_debug:
            logging.debug(
                f"Rank {rank}: _config_decoding_for_batch: "
                f"{len(resuming_seqs)} RESUMING sequences (decoded_length > 0). "
                f"First 5: {resuming_seqs[:5]}"
            )
            problematic = [
                s for s in resuming_seqs
                if s["gpu_pages_allocated"] == 0 and s["had_initial_gpu_reservation"]
            ]
            if problematic:
                logging.error(
                    f"Rank {rank}: POTENTIAL BUG: {len(problematic)} sequences have "
                    "decoded_length>0, gpu_pages_allocated=0, but had_initial_gpu_reservation=True! "
                    f"First 5: {problematic[:5]}"
                )

        if fresh_seqs and rank == 0 and cb_debug:
            logging.debug(
                f"_config_decoding_for_batch: {len(fresh_seqs)} FRESH sequences (decoded_length=0)"
            )

        assert model is not None, (
            "Model must be loaded before _config_decoding_for_batch(). "
            "Ensure _load_decode_model() was called first."
        )
        assert gpu_paged_kv_cache_manager is not None and gpu_paged_kv_cache_manager.is_initialized, (
            "GPU KV manager must be initialized before _config_decoding_for_batch(). "
            "Ensure _init_gpu_kv_with_actual_size() was called first."
        )

        alloc_ok = self._allocate_gpu_kv_for_decode(
            ctx,
            local_decode_indices,
            load_from_host=True,
            collective_preflight=True,
            **({"load_metrics": load_metrics} if load_metrics is not None else {}),
        )
        if alloc_ok:
            for local_idx in local_decode_indices:
                uuid = local_to_uuid_map[local_idx]
                seq = global_batch.get_sequence(uuid)
                seq.grant_gpu_pages(seq.get_gpu_pages_for_initial_load(
                    max_step_tokens=ctx.facts.max_step_tokens, crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                ), initial=True)
                sequences_with_gpu_kv.mark_resident(uuid)
        else:
            raise RuntimeError(
                f"Rank {rank}: collective GPU KV allocation preflight failed for "
                f"{len(local_decode_indices)} locally owned sequences; "
                "decode admission exceeded the available replica capacity"
            )

        if ctx.lifecycle_observer is not None and local_decode_indices:
            ctx.lifecycle_observer.on_sequences_resumed(
                [global_batch.get_sequence(local_to_uuid_map[i]).global_idx for i in local_decode_indices]
            )
        if rank == 0:
            logging.info(
                f"[DECODE] Config completed: {(time.perf_counter() - start_time) * 1000:.1f}ms, "
                f"{len(decode_uuids)} sequences"
            )

    def install_decode_kv_append_callbacks(
        self,
        batch,
        batch_sequences,
        *,
        kv_worker_view,
        aux_view,
        torch_device,
        sync_kv: bool,
        phase_state,
        attn_wrapper,
        attn_wrapper_base,
        aux_layers_with_slots: Callable[[], Any],
        decode_phase_context_fn: Callable[[], DecodePhaseContext],
        ensure_async_dma: Callable[[], DecodeRoundAsyncChannel],
        owns_host_kv: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        """Install per-step primary and auxiliary decode host-KV append callbacks.

        Binds the five-field deferred-KV channel directly on ``self._kv_state``.
        Under replicated decode groups (G > 1), only the single host-KV owner
        slices and writes its owned rows so followers never issue duplicate
        writes to the same host cache lines.
        """
        state = self._require_kv_state()
        if owns_host_kv is None:
            _owned_row_indices = list(range(len(batch_sequences)))
        else:
            _owned_row_indices = [
                idx for idx, seq in enumerate(batch_sequences) if owns_host_kv(seq)
            ]

        if kv_worker_view is None or not _owned_row_indices:
            state.update_deferred_kv_channel(
                batch=None,
                entries=[],
                entries_aux=[],
                worker_view=None,
                worker_view_aux=None,
            )
            phase_state.bind_kv_append(attn_wrapper, kv_append_callback=None)
            phase_state.bind_kv_append(
                attn_wrapper_base,
                kv_append_callback=None,
                kv_append_callback_aux=None,
            )
            return

        _owned_all_rows = len(_owned_row_indices) == len(batch_sequences)
        current_batch = (
            list(batch)
            if _owned_all_rows
            else [batch[idx] for idx in _owned_row_indices]
        )
        _kv_seq_ids = []
        _kv_seq_lengths = []
        for idx in _owned_row_indices:
            seq = batch_sequences[idx]
            _kv_seq_ids.append(seq.global_idx)
            _kv_seq_lengths.append(seq.current_context_length - 1)
        deferred_entries: List[Any] = []
        deferred_entries_aux: List[Any] = []
        state.update_deferred_kv_channel(
            batch=(_kv_seq_ids, _kv_seq_lengths),
            entries=deferred_entries,
            entries_aux=deferred_entries_aux,
            worker_view=kv_worker_view,
            worker_view_aux=aux_view,
        )

        def _slice_owned(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if tensor is None or _owned_all_rows:
                return tensor
            return tensor[_owned_row_indices].contiguous()

        if sync_kv:
            # SYNC MODE: Immediately write each layer's KV to host (no deferral)
            _sync_kv_seq_ids = _kv_seq_ids
            _sync_kv_seq_lengths = _kv_seq_lengths
            _sync_kv_worker_view = kv_worker_view

            def kv_append_callback(
                layer_idx: int,
                k_tensor: torch.Tensor,
                v_tensor: torch.Tensor = None,
            ):
                k_tensor = _slice_owned(k_tensor)
                v_tensor = _slice_owned(v_tensor)
                if k_tensor.dim() == 3:
                    k_tensor = k_tensor.unsqueeze(2)
                if v_tensor is not None and v_tensor.dim() == 3:
                    v_tensor = v_tensor.unsqueeze(2)
                torch.cuda.synchronize(torch_device)
                task = _sync_kv_worker_view.async_append_decode_kv_to_host(
                    layer_idx=layer_idx,
                    sequence_ids=_sync_kv_seq_ids,
                    k_tensor=k_tensor,
                    v_tensor=v_tensor,
                    sequence_lengths=_sync_kv_seq_lengths,
                )
                if task is not None:
                    task.wait()
        else:
            def kv_append_callback(
                layer_idx: int,
                k_tensor: torch.Tensor,
                v_tensor: torch.Tensor = None,
            ):
                deferred_entries.append(
                    (layer_idx, _slice_owned(k_tensor), _slice_owned(v_tensor))
                )

        phase_state.bind_kv_append(
            attn_wrapper, kv_append_callback=kv_append_callback
        )
        # Also bind to AttnWrapperBase for models using the unified wrapper system
        phase_state.bind_kv_append(
            attn_wrapper_base, kv_append_callback=kv_append_callback
        )

        # DSA: auxiliary KV append callback for indexer host cache.
        if aux_view is not None:
            valid_layers = aux_layers_with_slots()
            if sync_kv:
                decode_ctx = decode_phase_context_fn()
                async_dma = ensure_async_dma()

                def _aux_layers_value():
                    return valid_layers

                def _wait_aux_pending() -> int:
                    return self._wait_pending_kv_append_tasks(
                        decode_ctx,
                        async_dma=async_dma,
                    ).num_tasks

                def kv_append_callback_aux(
                    layer_idx: int,
                    k_tensor: torch.Tensor,
                    v_tensor: torch.Tensor = None,
                    scale_tensor: torch.Tensor = None,
                ):
                    self._append_decode_kv_to_host_aux_async(
                        decode_ctx,
                        async_dma,
                        layer_idx,
                        current_batch,
                        _slice_owned(k_tensor),
                        _slice_owned(v_tensor),
                        _slice_owned(scale_tensor),
                        _aux_layers_with_slots=_aux_layers_value,
                        _wait_pending_kv_append_tasks=_wait_aux_pending,
                    )
            else:
                def kv_append_callback_aux(
                    layer_idx: int,
                    k_tensor: torch.Tensor,
                    v_tensor: torch.Tensor = None,
                    scale_tensor: torch.Tensor = None,
                ):
                    if valid_layers is not None and layer_idx not in valid_layers:
                        return
                    deferred_entries_aux.append(
                        (
                            layer_idx,
                            _slice_owned(k_tensor),
                            _slice_owned(v_tensor),
                            _slice_owned(scale_tensor),
                        )
                    )
            phase_state.bind_kv_append(
                attn_wrapper_base, kv_append_callback_aux=kv_append_callback_aux
            )
        else:
            phase_state.bind_kv_append(
                attn_wrapper_base, kv_append_callback_aux=None
            )

    def _flush_deferred_kv_to_host(
        self,
        async_dma: Optional[DecodeRoundAsyncChannel] = None,
        *,
        _ensure_host_kv_append_capacity: Callable[[List[int], List[int]], None],
    ) -> None:
        """Flush all deferred KV host offload entries accumulated during forward.

        Batch-launch D2H copies for all layers (primary MLA KV + the DSA
        auxiliary indexer KV if present). The C++ async append APIs order their
        dedicated D2H stream after the producer stream with a CUDA event, so this
        function must not synchronize the CPU with the producer stream first.

        The round DMA channel retains sources for the per-step drain.
        """
        state = self._require_kv_state()
        dma = async_dma if async_dma is not None else self._async_dma
        entries = state.deferred_kv_entries
        entries_aux = state.deferred_kv_entries_aux
        if not entries and not entries_aux:
            return

        worker_view = state.deferred_kv_worker_view
        batch_info = state.deferred_kv_batch
        aux_view = state.deferred_kv_worker_view_aux
        if entries_aux and aux_view is None:
            raise RuntimeError(
                "DSA auxiliary host KV worker view is required for deferred aux KV offload"
            )
        if (worker_view is None or batch_info is None) and not aux_view:
            state.clear_deferred_kv_channel(reset_views=False)
            return

        if dma is None:
            raise RuntimeError("DecodeRoundAsyncChannel is required for deferred KV flush")

        sequence_ids, sequence_lengths = batch_info if batch_info is not None else (None, None)
        if sequence_ids is not None and sequence_lengths is not None:
            _ensure_host_kv_append_capacity(sequence_ids, sequence_lengths)

        def _assert_deferred_kv_rows(cache_name: str, layer_idx: int, tensor: torch.Tensor) -> None:
            if sequence_ids is None:
                return
            if tensor.shape[0] != len(sequence_ids):
                raise RuntimeError(
                    f"{cache_name} deferred KV row mismatch at layer {layer_idx}: "
                    f"tensor_rows={tensor.shape[0]}, sequence_ids={len(sequence_ids)}, "
                    f"gids={sequence_ids[:8] if sequence_ids is not None else []}, "
                    f"write_pos={sequence_lengths[:8] if sequence_lengths is not None else []}"
                )

        # Fire all D2H copies.
        _use_uva_kernel = os.environ.get(
            "BATCHGEN_KV_OFFLOAD_UVA_KERNEL", "1") == "1"

        if _use_uva_kernel and hasattr(worker_view, "async_append_decode_kv_to_host_batched_kernel"):
            if entries and worker_view is not None and sequence_ids is not None:
                _prepared_entries = []
                for layer_idx, k_tensor, v_tensor in entries:
                    if k_tensor.dim() == 3:
                        k_tensor = k_tensor.unsqueeze(2)
                    if v_tensor is not None and v_tensor.dim() == 3:
                        v_tensor = v_tensor.unsqueeze(2)
                    _assert_deferred_kv_rows("primary", layer_idx, k_tensor)
                    if v_tensor is not None:
                        _assert_deferred_kv_rows("primary_v", layer_idx, v_tensor)
                    _prepared_entries.append((layer_idx, k_tensor, v_tensor))
                    dma.record_kv_append(None, k_tensor, v_tensor)
                task = worker_view.async_append_decode_kv_to_host_batched_kernel(
                    entries=_prepared_entries,
                    sequence_ids=sequence_ids,
                    sequence_lengths=sequence_lengths,
                )
                dma.record_kv_append(task)

            if entries_aux and aux_view is not None and sequence_ids is not None:
                _prepared_aux = []
                for layer_idx, k_tensor, v_tensor, scale_tensor in (
                    _normalize_aux_kv_entry(entry) for entry in entries_aux
                ):
                    if k_tensor.dim() == 3:
                        k_tensor = k_tensor.unsqueeze(2)
                    _assert_deferred_kv_rows("aux", layer_idx, k_tensor)
                    _prepared_aux.append((layer_idx, k_tensor, None, scale_tensor))
                    dma.record_kv_append(None, k_tensor, scale_tensor)
                task = aux_view.async_append_decode_kv_to_host_batched_kernel(
                    entries=_prepared_aux,
                    sequence_ids=sequence_ids,
                    sequence_lengths=sequence_lengths,
                )
                dma.record_kv_append(task)
        else:
            if entries and worker_view is not None and sequence_ids is not None:
                for layer_idx, k_tensor, v_tensor in entries:
                    if k_tensor.dim() == 3:
                        k_tensor = k_tensor.unsqueeze(2)
                    if v_tensor is not None and v_tensor.dim() == 3:
                        v_tensor = v_tensor.unsqueeze(2)
                    _assert_deferred_kv_rows("primary", layer_idx, k_tensor)
                    if v_tensor is not None:
                        _assert_deferred_kv_rows("primary_v", layer_idx, v_tensor)

                    task = worker_view.async_append_decode_kv_to_host(
                        layer_idx=layer_idx,
                        sequence_ids=sequence_ids,
                        k_tensor=k_tensor,
                        v_tensor=v_tensor,
                        sequence_lengths=sequence_lengths,
                    )

                    dma.record_kv_append(task, k_tensor, v_tensor)

            if entries_aux and aux_view is not None and sequence_ids is not None:
                for layer_idx, k_tensor, v_tensor, scale_tensor in (
                    _normalize_aux_kv_entry(entry) for entry in entries_aux
                ):
                    if k_tensor.dim() == 3:
                        k_tensor = k_tensor.unsqueeze(2)
                    _assert_deferred_kv_rows("aux", layer_idx, k_tensor)

                    task = aux_view.async_append_decode_kv_to_host(
                        layer_idx=layer_idx,
                        sequence_ids=sequence_ids,
                        k_tensor=k_tensor,
                        v_tensor=None,
                        sequence_lengths=sequence_lengths,
                        scale_tensor=scale_tensor,
                    )

                    dma.record_kv_append(task, k_tensor, scale_tensor)

        # This function only LAUNCHES the D2H append tasks. The decode loop
        # drains them every step right after the sampled-token readback, in
        # a step-split slot of its own; see [KV_APPEND_DRAIN] in
        # ``decoding_continuous`` for why that drain must stay per step.
        state.clear_deferred_kv_channel(reset_views=True)

    def _ensure_host_kv_append_capacity(
        self, ctx,
        sequence_ids: List[int],
        sequence_lengths: List[int],
    ) -> None:
        if len(sequence_ids) != len(sequence_lengths):
            raise RuntimeError(
                f"host KV append metadata mismatch: ids={len(sequence_ids)} lengths={len(sequence_lengths)}"
            )
        if ctx.sched.pool is None:
            return
        # Resolve through SequenceBatch's maintained gid index. This runs on
        # every decode step, so rebuilding a gid -> entry dict here cost one
        # dict comprehension over the whole batch per step.
        grow_requests = []
        for global_idx, write_pos in zip(sequence_ids, sequence_lengths):
            seq = ctx.sched.pool.get_sequence_by_global_idx(int(global_idx))
            if seq is None:
                raise RuntimeError(f"host KV append for unknown global_idx={global_idx}")
            if int(write_pos) < 0:
                raise RuntimeError(
                    f"host KV append negative write position for gid={global_idx}: {write_pos}"
                )
            required_tokens = int(write_pos) + 1
            if int(seq.host_token_capacity) <= 0:
                raise RuntimeError(
                    f"host KV append for unallocated gid={global_idx}: "
                    f"write_pos={write_pos}, host_token_capacity={seq.host_token_capacity}, "
                    f"ctx={seq.current_context_length}, decoded={seq.decoded_length}, "
                    f"status={seq.status.name}"
                )
            if required_tokens > int(seq.kv_token_budget):
                raise RuntimeError(
                    f"host KV append would exceed token budget for gid={global_idx}: "
                    f"required_tokens={required_tokens}, kv_token_budget={seq.kv_token_budget}, "
                    f"ctx={seq.current_context_length}, decoded={seq.decoded_length}, "
                    f"status={seq.status.name}"
                )
            if required_tokens > int(seq.host_token_capacity):
                # The guards above bound required_tokens to the token budget,
                # so the owner's budget cap never engages here.
                growth_pages = seq.get_host_growth_pages(
                    required_tokens - int(seq.host_token_capacity)
                )
                grow_requests.append((int(global_idx), growth_pages))

        if not grow_requests:
            return

        # Host pages are allocated only by the rank-0 boundary planner.  A
        # deferred append is already inside a decode interval whose reservation
        # was validated before forward; reaching this branch means the scheduler
        # violated that invariant.  Growing here would bypass completion release,
        # eviction, mirrored DSA allocation, and G>1 host ownership.
        raise RuntimeError(
            "host KV append reached without a boundary reservation: "
            f"requests={grow_requests[:8]}; decode must enter the page-boundary "
            "planner before issuing the forward"
        )

    def _aux_layers_with_slots(self) -> Optional[frozenset]:
        """Logical layer ids that have a slot in the aux (indexer) KV pools.

        None = no layer mapping (every engine layer has an aux slot). A sparse
        model with interleaved indexer layers maps only its active indexer
        layers; skip layers' index-K is never read, so decode appends for them
        are dropped at the queueing choke points — the mapped host view
        hard-fails on unmapped layers by design.
        """
        state = self._require_kv_state()
        cached = state.aux_layers_with_slots_cache
        if cached is not False:
            return cached
        coord = state.gpu_paged_kv_cache_manager
        aux_mgr = getattr(coord, "auxiliary", None)
        if aux_mgr is None:
            # aux not initialized yet; do not cache
            return None
        aux_map = getattr(aux_mgr.config, "logical_to_physical_layer", None)
        result = None
        if aux_map is not None:
            result = frozenset(
                l for l, p in enumerate(aux_map) if p is not None and int(p) >= 0
            )
        state.set_aux_layers_with_slots_cache(result)
        return result

    def _append_decode_kv_to_host_aux_async(
        self, ctx,
        async_dma: DecodeRoundAsyncChannel,
        layer_idx: int,
        batch: List[int],
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor = None,
        scale_tensor: torch.Tensor = None,
        *,
        _aux_layers_with_slots: Callable[[], object],
        _wait_pending_kv_append_tasks: Callable[..., int],
    ) -> None:
        """Fire-and-forget auxiliary (indexer) KV append to host.

        Uses the auxiliary host worker view and the shared pending task list,
        so one flush drains primary and auxiliary appends together.

        ``scale_tensor`` carries the fp32 per-token scales that a page-split
        FP8 aux region requires alongside the quantized keys; an AoS region
        rejects it. The host view validates the pairing, so a producer that
        forgets the scales fails loud instead of leaving a page's scale region
        at its previous contents.

        The round DMA channel retains sources for the per-step drain.
        """
        aux_view = ctx.host_view_aux
        if aux_view is None or not batch:
            return
        valid_layers = _aux_layers_with_slots()
        if valid_layers is not None and layer_idx not in valid_layers:
            return

        sequence_ids = []
        sequence_lengths = []
        for local_idx in batch:
            uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
            seq = ctx.sched.pool.get_sequence(uuid)
            sequence_ids.append(seq.global_idx)
            write_pos = seq.current_context_length - 1
            sequence_lengths.append(write_pos)

        if k_tensor.dim() == 3:
            k_tensor = k_tensor.unsqueeze(2)

        # Launch async D2H — no CPU-side sync needed (same as primary path).
        task = aux_view.async_append_decode_kv_to_host(
            layer_idx=layer_idx,
            sequence_ids=sequence_ids,
            k_tensor=k_tensor,
            v_tensor=None,
            sequence_lengths=sequence_lengths,
            scale_tensor=scale_tensor,
        )

        pending_count = async_dma.record_kv_append(task, k_tensor, scale_tensor)
        MAX_PENDING_KV_TASKS = 256
        if pending_count >= MAX_PENDING_KV_TASKS:
            _wait_pending_kv_append_tasks()

    def _wait_pending_kv_append_tasks(
        self, ctx,
        *,
        sync_distributed_errors: bool = False,
        defer_errors: bool = False,
        device_sync: bool = True,
        async_dma: DecodeRoundAsyncChannel,
        cohort_shutdown_probe: Optional[Callable[[], bool]] = None,
        deadline_check=None,
    ) -> WaitOutcome:
        """
        Wait for all pending KV append tasks at page boundary.
        Returns the count, deferred errors, and whether shutdown aborted the drain.
    
        CRITICAL: Also syncs CUDA to ensure all D2H DMA operations complete.
        Without this, KV data may not be fully written to host memory when
        sequences are later resumed, causing KV corruption.

        Deferred readback and bounded shutdown use each task's completion
        event without waiting for unrelated work on the device.
        With a shutdown probe, poll unfinished tasks, the current CUDA stream,
        and error consensus regardless of whether errors are deferred. Retain
        source keepalives until task and stream completion for bounded quiesce.
        """
        if deadline_check is not None:
            cohort_shutdown_probe = make_wait_probe(
                "KV append drain", deadline_check=deadline_check, shutdown_probe=cohort_shutdown_probe,
            )
        pending_tasks = async_dma.pending_kv_append_tasks
        num_tasks = len(pending_tasks)
        local_errors = []
        waited_count = 0

        def aborted_outcome():
            async_dma.record_deferred_wait_errors(local_errors)
            return WaitOutcome(
                waited_count, async_dma.deferred_kv_append_wait_errors or None,
                aborted_for_shutdown=True,
            )

        for task in pending_tasks:
            if cohort_shutdown_probe is not None:
                if cohort_shutdown_probe():
                    return aborted_outcome()
                if not callable(getattr(task, "done", None)):
                    raise ValueError("bounded KV append wait requires task.done()")
                spins = 0
                while not task.done():
                    if cohort_shutdown_probe():
                        return aborted_outcome()
                    if spins < 4096:
                        spins += 1
                    else:
                        time.sleep(0.0005)
            try:
                task.wait()
            except Exception as e:
                local_errors.append(f"{type(e).__name__}: {e}")
            waited_count += 1

        # Shutdown may also arrive during the final completed task's wait.
        # Do not enter the device-wide sync or release keepalives in that case.
        if cohort_shutdown_probe is not None and cohort_shutdown_probe():
            return aborted_outcome()
    
        # Native task completion includes its private D2H stream's event sync
        # (also for each child of DualAsyncKVTask). Only the issuing thread's
        # current stream remains to drain here; no task exposes a .stream.
        if device_sync and num_tasks > 0:
            if cohort_shutdown_probe is None:
                try:
                    torch.cuda.synchronize(ctx.facts.device)
                except Exception as e:
                    local_errors.append(f"{type(e).__name__}: {e}")
            else:
                # An errored append can still own buffers used by the current
                # stream. Never release those keepalives before it drains.
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=cohort_shutdown_probe):
                    return aborted_outcome()

        # Keep all source tensors alive through the task waits and device sync.
        if local_errors:
            async_dma.retain_failed_kv_append_keepalives()
        async_dma.clear_pending_kv_appends()
        async_dma.record_deferred_wait_errors(local_errors)
        # An error-sync abort must not record these same errors twice.
        local_errors.clear()
        if sync_distributed_errors and ctx.facts.world_size > 1:
            wait_errors = async_dma.deferred_kv_append_wait_errors
            if cohort_shutdown_probe is None:
                _gloo = _get_kv_preflight_gloo_group(ctx.facts.world_size)
                _err_dev = getattr(ctx.facts, "device", None)
                if _gloo is not None and callable(getattr(dist, "all_reduce", None)):
                    _err_flag = torch.tensor(
                        [1 if wait_errors else 0], dtype=torch.int32
                    )
                    dist.all_reduce(_err_flag, group=_gloo)
                    _has_any_err = int(_err_flag.item()) != 0
                elif (
                    callable(getattr(dist, "all_reduce", None))
                    and callable(getattr(dist, "is_initialized", None))
                    and dist.is_initialized()
                    and getattr(_err_dev, "type", None) == "cuda"
                ):
                    _err_flag = torch.tensor(
                        [1 if wait_errors else 0], dtype=torch.int32, device=_err_dev
                    )
                    dist.all_reduce(_err_flag)
                    _has_any_err = int(_err_flag.item()) != 0
                else:
                    _has_any_err = True
                if _has_any_err:
                    error_payload = {
                        "rank": ctx.facts.rank,
                        "errors": wait_errors,
                    } if wait_errors else None
                    all_errors = [None] * ctx.facts.world_size
                    if _gloo is not None:
                        dist.all_gather_object(all_errors, error_payload, group=_gloo)
                    else:
                        dist.all_gather_object(all_errors, error_payload)
                else:
                    all_errors = [None] * ctx.facts.world_size
            else:
                error_payload = {
                    "rank": ctx.facts.rank,
                    "errors": wait_errors,
                } if wait_errors else None
                completed, all_errors = bounded_all_gather_object(
                    error_payload, world_size=ctx.facts.world_size,
                    device=ctx.facts.device, probe=cohort_shutdown_probe,
                    serializer="json",
                )
                if not completed:
                    return aborted_outcome()
            async_dma.take_deferred_wait_errors()
            flat_errors = [e for e in all_errors if e is not None]
            if flat_errors:
                raise RuntimeError(
                    f"KV append/offload failed on at least one rank: {flat_errors[:8]}"
                )
        elif defer_errors and not sync_distributed_errors:
            return WaitOutcome(num_tasks, async_dma.deferred_kv_append_wait_errors or None)
        else:
            wait_errors = async_dma.take_deferred_wait_errors()
            if wait_errors:
                raise RuntimeError(
                    f"Rank {ctx.facts.rank}: KV append/offload failed: {wait_errors[:4]}"
                )
        return WaitOutcome(num_tasks)

    # ---- Host-to-GPU KV load -----------------------------------------------

    def _resolve_populated_load_max_pages(
        self,
        ctx,
        gpu_manager,
        global_sequence_ids: Sequence[int],
    ) -> Optional[List[int]]:
        """Exact populated local GPU page count per sequence for Host->GPU load."""
        sched = getattr(ctx, "sched", None)
        pool = getattr(sched, "pool", None)
        if pool is None or not hasattr(pool, "get_sequence_by_global_idx"):
            return None
        geometry = getattr(gpu_manager, "geometry", None)
        if geometry is None:
            return None
        max_pages: List[int] = []
        for gid in global_sequence_ids:
            seq = pool.get_sequence_by_global_idx(int(gid))
            if seq is None:
                return None
            ctx_len = int(seq.current_context_length)
            if ctx_len <= 0:
                max_pages.append(0)
            else:
                max_pages.append(int(geometry.required_pages(ctx_len)))
        return max_pages

    def _prepare_dual_kv_load_pointers(
        self, ctx,
        gpu_manager: DualKVCacheCoordinator,
        new_global_ids: List[int],
        existing_global_ids: Optional[List[int]] = None,
        max_pages_per_sequence: Optional[Sequence[int] | torch.Tensor] = None,
    ) -> _DualKVLoadPointers:
        from batchgen.kv_cache.dual_host_kv_coordinator import DualHostKVCoordinator
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        if not isinstance(gpu_manager, DualKVCacheCoordinator):
            raise RuntimeError("DSA dual KV load requires DualKVCacheCoordinator")
        if not new_global_ids:
            raise ValueError("_prepare_dual_kv_load_pointers requires non-empty sequence ids")

        sequence_tensor = torch.tensor(new_global_ids, dtype=torch.int64, device="cpu")
        host_view = ctx.host_view
        use_flat_2d = (
            getattr(gpu_manager, "kv_ownership", None) is None
            and isinstance(host_view, DualHostKVCoordinator)
            and host_view.supports_flat_2d_load()
        )
        primary_total = None
        aux_total = None
        skip_offsets = None
        if hasattr(gpu_manager, "get_load_skip_leading_pages"):
            candidate_skips = gpu_manager.get_load_skip_leading_pages(new_global_ids)
            if any(int(v) > 0 for v in candidate_skips.tolist()):
                skip_offsets = candidate_skips
        if max_pages_per_sequence is None:
            max_pages_per_sequence = self._resolve_populated_load_max_pages(
                ctx, gpu_manager, new_global_ids
            )
        if use_flat_2d:
            (
                primary_counts,
                primary_total,
                primary_k,
                primary_v,
            ) = gpu_manager.primary.get_flat_2d_page_pointers_for_sequences(
                new_global_ids,
                skip_leading_pages=skip_offsets,
                max_pages_per_sequence=max_pages_per_sequence,
            )
            (
                aux_counts,
                aux_total,
                aux_k,
                aux_v,
            ) = gpu_manager.auxiliary.get_flat_2d_page_pointers_for_sequences(
                new_global_ids,
                skip_leading_pages=skip_offsets,
                max_pages_per_sequence=max_pages_per_sequence,
            )
        else:
            if skip_offsets is not None:
                raise RuntimeError(
                    "_prepare_dual_kv_load_pointers: skipping already-resident "
                    "shared prefix pages during async H2D load requires flat "
                    "2D host-KV load support on both views"
                )
            primary_k, primary_v = (
                gpu_manager.primary.get_padded_3d_page_pointers_for_sequences(
                    new_global_ids
                )
            )
            primary_counts = gpu_manager.primary.export_sequence_page_counts(
                new_global_ids
            )
            aux_k, aux_v = (
                gpu_manager.auxiliary.get_padded_3d_page_pointers_for_sequences(
                    new_global_ids
                )
            )
            aux_counts = gpu_manager.auxiliary.export_sequence_page_counts(
                new_global_ids
            )
            if max_pages_per_sequence is not None:
                max_list = (
                    [int(v) for v in max_pages_per_sequence.tolist()]
                    if isinstance(max_pages_per_sequence, torch.Tensor)
                    else [int(v) for v in max_pages_per_sequence]
                )
                if len(max_list) != len(new_global_ids):
                    raise ValueError(
                        "_prepare_dual_kv_load_pointers: max_pages_per_sequence "
                        f"length ({len(max_list)}) must match sequence_ids length "
                        f"({len(new_global_ids)})"
                    )
                if any(v < 0 for v in max_list):
                    raise ValueError(
                        "_prepare_dual_kv_load_pointers: max_pages_per_sequence "
                        "entries must be non-negative"
                    )
                cap_tensor = torch.tensor(max_list, dtype=torch.int32, device="cpu")
                primary_counts = torch.minimum(primary_counts, cap_tensor)
                aux_counts = torch.minimum(aux_counts, cap_tensor)
        if primary_counts.tolist() != aux_counts.tolist():
            raise RuntimeError(
                f"DSA dual load page-count mismatch: "
                f"primary={primary_counts.tolist()} aux={aux_counts.tolist()}"
            )

        primary_host_ids = aux_host_ids = None
        if getattr(gpu_manager, "kv_ownership", None) is not None:
            if not isinstance(host_view, DualHostKVCoordinator):
                raise RuntimeError(
                    "context-parallel dual KV restore requires "
                    "DualHostKVCoordinator"
                )
            counts = [int(c) for c in primary_counts.tolist()]
            aux_view = host_view.require_auxiliary(
                "_prepare_dual_kv_load_pointers"
            )
            primary_host_ids = _owned_host_page_id_tensor(
                gpu_manager.primary, host_view.primary, new_global_ids, counts
            )
            aux_host_ids = _owned_host_page_id_tensor(
                gpu_manager.auxiliary, aux_view, new_global_ids, counts
            )

        return _DualKVLoadPointers(
            sequence_tensor=sequence_tensor,
            primary_k_ptrs=primary_k,
            primary_v_ptrs=primary_v,
            primary_page_counts=primary_counts,
            aux_k_ptrs=aux_k,
            aux_v_ptrs=aux_v,
            aux_page_counts=aux_counts,
            primary_host_page_ids=primary_host_ids,
            aux_host_page_ids=aux_host_ids,
            primary_total_pages_per_seq=primary_total,
            aux_total_pages_per_seq=aux_total,
            primary_host_page_offsets=skip_offsets,
            aux_host_page_offsets=skip_offsets,
        )

    def _launch_dual_host_kv_load(
        self, ctx, pointers: _DualKVLoadPointers,
        *,
        on_primary_launched: Optional[Callable[[object], None]] = None,
    ) -> DualAsyncKVTask:
        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )

        host_view = ctx.host_view
        if not isinstance(host_view, DualHostKVCoordinator):
            raise RuntimeError("DSA dual KV load requires DualHostKVCoordinator")
        if pointers.primary_host_page_ids is not None:
            return host_view.async_load_owned_kv_pages_to_device_dual(
                primary_host_page_ids=pointers.primary_host_page_ids,
                primary_active_page_counts=pointers.primary_page_counts,
                primary_k_device_ptrs=pointers.primary_k_ptrs,
                primary_v_device_ptrs=pointers.primary_v_ptrs,
                aux_host_page_ids=pointers.aux_host_page_ids,
                aux_active_page_counts=pointers.aux_page_counts,
                aux_k_device_ptrs=pointers.aux_k_ptrs,
                aux_v_device_ptrs=pointers.aux_v_ptrs,
                tensors=pointers,
            )
        return host_view.async_load_layer_paged_kv_to_device_dual(
            sequence_ids=pointers.sequence_tensor,
            primary_active_page_counts=pointers.primary_page_counts,
            primary_k_device_ptrs=pointers.primary_k_ptrs,
            primary_v_device_ptrs=pointers.primary_v_ptrs,
            aux_active_page_counts=pointers.aux_page_counts,
            aux_k_device_ptrs=pointers.aux_k_ptrs,
            aux_v_device_ptrs=pointers.aux_v_ptrs,
            primary_total_pages_per_seq=pointers.primary_total_pages_per_seq,
            aux_total_pages_per_seq=pointers.aux_total_pages_per_seq,
            primary_host_page_offsets=pointers.primary_host_page_offsets,
            aux_host_page_offsets=pointers.aux_host_page_offsets,
            tensors=pointers,
            on_primary_launched=on_primary_launched,
        )

    def _begin_async_kda_restore(
        self, ctx, new_load_global: Sequence[int]
    ):
        """Launch pipelined async KDA decode-state restore right after load launch."""
        trajectories = getattr(ctx.sched, "trajectories", None)
        kda_store = getattr(trajectories, "kda_record_store", None)
        if kda_store is None or not new_load_global:
            return None, None
        from batchgen.worker import kda_lifecycle

        begin_fn = getattr(kda_lifecycle, "begin_restore_decode_states", None)
        if not callable(begin_fn):
            return None, None
        prior_handle = _PENDING_KDA_RESTORE_BY_STORE.pop(id(kda_store), None)
        if prior_handle is not None:
            finish_fn = getattr(
                kda_lifecycle, "finish_restore_decode_states", None
            )
            if callable(finish_fn):
                finish_fn(ctx, prior_handle)
            else:
                abort_fn = getattr(
                    kda_lifecycle, "abort_restore_decode_states", None
                )
                if callable(abort_fn):
                    abort_fn(prior_handle)
        kda_group_size, kda_group_rank, _ = trajectories.group_geometry(
            decode_attn_tp_size=ctx.facts.attn_tp_size,
            rank=ctx.facts.rank,
        )
        pending = begin_fn(
            kda_store,
            [int(gid) for gid in new_load_global],
            group_size=kda_group_size,
            group_rank=kda_group_rank,
            rank=ctx.facts.rank,
        )
        if pending is None:
            return None, None
        _PENDING_KDA_RESTORE_BY_STORE[id(kda_store)] = pending
        return pending, (
            lambda _store=kda_store: _abort_pending_kda_restore_for_store(
                _store
            )
        )

    def _load_host_kv_to_gpu(
        self, ctx,
        manager: GPUPagedKVCacheManager,
        global_sequence_ids: List[int],
        *,
        metrics: dict | None = None,
    ) -> None:
        """Copy prefetched host KV pages into the GPU cache."""
        if not global_sequence_ids:
            return

        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        copy_start = time.perf_counter()
        worker_view = getattr(ctx.core_engine, "host_paged_kv_worker_view", None)
        if worker_view is None:
            raise RuntimeError("Host paged KV worker view is not bound to the core engine")

        if BATCHGEN_CB_DEBUG:
            resuming_seq_info = []
            for global_idx in global_sequence_ids:
                seq = ctx.sched.pool.get_sequence_by_global_idx(global_idx)
                if seq and seq.decoded_length > 0:
                    resuming_seq_info.append({
                        "global_idx": global_idx,
                        "decoded_length": seq.decoded_length,
                        "current_context_length": seq.current_context_length,
                    })
            if resuming_seq_info:
                logging.debug(
                    "Rank %s: _load_host_kv_to_gpu loading KV for %d RESUMING sequences. First 5: %s",
                    ctx.facts.rank, len(resuming_seq_info), resuming_seq_info[:5],
                )

        logging.debug(
            f"Rank {ctx.facts.rank}: _load_host_kv_to_gpu launching async load for "
            f"{len(global_sequence_ids)} sequences..."
        )

        from batchgen.kv_cache.dual_host_kv_coordinator import (
            invoke_flat_paged_kv_load,
            load_replicated_host_kv_sharded,
        )

        if load_replicated_host_kv_sharded(
            ctx,
            manager,
            global_sequence_ids,
            metrics=metrics,
            max_pages_per_sequence=self._resolve_populated_load_max_pages(
                ctx, manager, global_sequence_ids
            ),
        ):
            return

        if isinstance(manager, DualKVCacheCoordinator):
            pointers = self._prepare_dual_kv_load_pointers(ctx, manager, global_sequence_ids)
            load_task = self._launch_dual_host_kv_load(ctx, pointers)
        else:
            if getattr(manager, "kv_ownership", None) is not None:
                raise RuntimeError(
                    "context-parallel host KV restore is implemented only "
                    "for the dual (DSA) KV coordinator; single-pool "
                    "managers must not run under kv_ownership"
                )
            sequence_tensor = torch.tensor(global_sequence_ids, dtype=torch.int64, device="cpu")
            if hasattr(worker_view, "async_load_layer_paged_kv_to_device_flat"):
                skip_offsets = None
                if hasattr(manager, "get_load_skip_leading_pages"):
                    candidate_skips = manager.get_load_skip_leading_pages(
                        global_sequence_ids
                    )
                    if any(int(v) > 0 for v in candidate_skips.tolist()):
                        skip_offsets = candidate_skips
                max_pages = self._resolve_populated_load_max_pages(
                    ctx, manager, global_sequence_ids
                )
                (
                    active_sequence_page_counts,
                    total_pages_per_seq,
                    k_ptrs,
                    v_ptrs,
                ) = manager.get_flat_2d_page_pointers_for_sequences(
                    global_sequence_ids,
                    skip_leading_pages=skip_offsets,
                    max_pages_per_sequence=max_pages,
                )
                if all(int(c) == 0 for c in active_sequence_page_counts.tolist()):
                    load_task = None
                else:
                    load_task = invoke_flat_paged_kv_load(
                        worker_view,
                        sequence_ids=sequence_tensor,
                        active_page_counts=active_sequence_page_counts,
                        total_pages_per_seq=total_pages_per_seq,
                        k_device_ptrs=k_ptrs,
                        v_device_ptrs=v_ptrs,
                        tensors=(
                            sequence_tensor,
                            active_sequence_page_counts,
                            total_pages_per_seq,
                            k_ptrs,
                            v_ptrs,
                        ),
                        host_page_offsets=skip_offsets,
                    )
            else:
                k_ptrs, v_ptrs = manager.get_padded_3d_page_pointers()
                active_sequence_page_counts = manager.export_active_sequence_page_counts()
                load_task = worker_view.async_load_layer_paged_kv_to_device(
                    sequence_ids=sequence_tensor,
                    active_page_counts=active_sequence_page_counts,
                    k_device_ptrs=k_ptrs,
                    v_device_ptrs=v_ptrs,
                )

        if load_task is not None:
            load_task.wait()
            torch.cuda.synchronize(ctx.facts.device)

        load_duration = time.perf_counter() - copy_start
        if metrics is not None:
            if isinstance(manager, DualKVCacheCoordinator):
                size = _loaded_page_bytes(manager.primary, pointers.primary_page_counts)
                size += _loaded_page_bytes(manager.auxiliary, pointers.aux_page_counts)
            else:
                size = _loaded_page_bytes(manager, active_sequence_page_counts)
            metrics["host_kv_load"] += load_duration
            metrics["host_kv_bytes"] += size
        logging.debug(
            "Rank %s Loaded host KV for %d sequences into GPU cache in %.3fs",
            ctx.facts.rank, len(global_sequence_ids), load_duration,
        )

    # ---- Decode capacity snapshot ------------------------------------------

    def _snapshot_decode_capacity(self, ctx) -> DecodeCapacitySnapshot:
        """Collect the live GPU-KV capacity before decode admission.

        Total pages are immutable after initialization and must match on every
        rank.  Free pages are dynamic; the pure reducer takes the tightest rank
        in each replicated attention group so the admission plan is safe for all
        ranks that will allocate the selected sequence.

        The whole read — local stats and the cross-rank all_gather — runs inside
        the manager's ``capacity_snapshot()`` section (#424), so the phase
        switch cannot release the pool underneath a decision that is already
        being taken against it: a release attempted here fails loud instead of
        producing a plan for pages that no longer exist.
        """
        manager = ctx.gpu_kv
        if manager is None or not manager.is_initialized:
            raise RuntimeError(
                "GPU KV manager must be initialized before taking a decode capacity snapshot"
            )
        with manager.capacity_snapshot():
            stats = manager.get_stats()
            if ctx.facts.world_size == 1:
                local = torch.tensor(
                    [int(stats.num_total_pages), int(stats.num_free_pages)],
                    dtype=torch.int64,
                )
                rank_stats = [local]
            else:
                if not dist.is_initialized():
                    raise RuntimeError(
                        "distributed process group is required for a multi-rank decode capacity snapshot"
                    )
                _gloo_fn = globals().get("_get_kv_preflight_gloo_group")
                gloo_group = _gloo_fn(ctx.facts.world_size) if _gloo_fn is not None else None
                if gloo_group is not None:
                    local = torch.tensor(
                        [int(stats.num_total_pages), int(stats.num_free_pages)],
                        dtype=torch.int64,
                    )
                    rank_stats = [
                        torch.zeros_like(local) for _ in range(ctx.facts.world_size)
                    ]
                    dist.all_gather(rank_stats, local, group=gloo_group)
                else:
                    local = torch.tensor(
                        [int(stats.num_total_pages), int(stats.num_free_pages)],
                        dtype=torch.int64,
                        device=ctx.facts.device,
                    )
                    rank_stats = [
                        torch.zeros_like(local) for _ in range(ctx.facts.world_size)
                    ]
                    dist.all_gather(rank_stats, local)
        return reduce_decode_capacity_snapshot(
            tuple(int(item[0].item()) for item in rank_stats),
            tuple(int(item[1].item()) for item in rank_stats),
            world_size=ctx.facts.world_size,
            attn_tp_size=ctx.facts.attn_tp_size,
        )

    # ---- Page-boundary decision request ------------------------------------

    def _make_boundary_decision_request(
        self, ctx,
        decode_uuids: List[str],
        global_seq_state: Dict[str, Dict],
        global_candidate_info: Dict[str, Dict],
        per_rank_free: List[int],
        per_rank_total: List[int],
        chunk_size: int,
        per_node_host_stats: Optional[List[Dict[str, int]]],
        max_rank_bsz,
        per_rank_free_state_slots: Tuple[int, ...] = (),
    ) -> BoundaryDecisionRequest:
        """Snapshot the boundary-decision inputs (rank 0 only).

        ``seq_meta`` is sourced from ``global_batch`` (rank 0 holds every
        sequence) for the union of decode + loadable-candidate uuids,
        replacing the handler's direct ``global_batch`` reads. Entries are
        omitted for uuids with no sequence — the handler treats a missing
        entry as ``global_idx = inf`` / ``priority = 0``, matching the
        legacy ``if seq is not None else ...`` fallbacks.
        """
        seq_meta: Dict[str, BoundarySeqMeta] = {}
        for uuid in set(decode_uuids) | set(global_candidate_info.keys()):
            seq = ctx.sched.pool.get_sequence(uuid)
            if seq is None:
                continue
            seq_meta[uuid] = BoundarySeqMeta(
                global_idx=seq.global_idx,
                priority=getattr(seq, 'priority', 0),
                current_context_length=getattr(seq, 'current_context_length', 0),
                host_token_capacity=getattr(seq, 'host_token_capacity', 0),
                host_pages_allocated=getattr(seq, 'host_pages_allocated', 0),
            )
        return BoundaryDecisionRequest(
            decode_uuids=tuple(decode_uuids),
            global_seq_state=global_seq_state,
            global_candidate_info=global_candidate_info,
            per_rank_free=tuple(per_rank_free),
            per_rank_total=tuple(per_rank_total),
            chunk_size=chunk_size,
            per_node_host_stats=tuple(per_node_host_stats) if per_node_host_stats else None,
            seq_meta=seq_meta,
            world_size=ctx.facts.world_size,
            num_gpus_per_node=ctx.facts.local_world_size,
            max_rank_bsz=max_rank_bsz,
            page_size=ctx.facts.page_size,
            max_step_tokens=ctx.facts.max_step_tokens,
            draft_kv_pages_per_seq=ctx.facts.draft_kv_pages_per_seq,
            enable_host_kv_eviction=ctx.facts.enable_host_kv_eviction,
            attn_tp_size=ctx.facts.attn_tp_size,
            kv_ownership=getattr(ctx.gpu_kv, "kv_ownership", None),
            per_rank_free_state_slots=tuple(per_rank_free_state_slots),
        )

    def _integrate_pending_async_load(
        self, ctx,
        pending_async_task: Optional[object],
        pending_load_uuids: List[str],
        pending_load_local_indices: List[int],
        pending_load_global_ids: List[int],
        decode_uuids: List[str],
        batch: List[int],
        gpu_manager,
        *,
        _finalize_async_load_minimal: Callable[
            ..., Tuple[List[str], List[int]]
        ],
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[str], List[int]]:
        """Complete an in-flight boundary GPU-KV load and fold its rows in.

        A launched boundary load has already allocated GPU pages -- and
        registered their shared-page keys -- for rows that are NOT yet in
        ``decode_uuids``; only the finalize step moves them in. Every decode
        exit that drops its pending-load state must therefore run this first:
        an exit that forgets the pending rows strands their GPU pages (no
        later path frees pages for a row outside ``decode_uuids``), and the
        next load of such a row finds its own stale keyed pages still mapped
        and fails the writable-page sharing guard, which the collective
        converts into a cohort-fatal SCHED_INVARIANT.

        All ranks hold identical ``pending_load_uuids`` and reach this from
        broadcast boundary decisions, so the wait/barrier/finalize protocol
        stays rank-aligned.

        The finalize arrives as an injected collaborator rather than a sibling
        call: its worker delegator carries the load-tensor holder across the
        call and stamps the decode row epoch afterwards, so an engine-to-engine
        call would silently drop both.
        """
        from batchgen.worker.bounded_collective import (
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary pending load", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        if probe is None:
            if pending_async_task is not None:
                pending_async_task.wait()
                torch.cuda.synchronize(ctx.facts.device)
            _gloo_fn = globals().get("_get_kv_preflight_gloo_group")
            gloo_group = _gloo_fn(ctx.facts.world_size) if _gloo_fn is not None else None
            if gloo_group is not None:
                dist.barrier(group=gloo_group)
            else:
                dist.barrier()
        else:
            if pending_async_task is not None:
                spins = 0
                while not pending_async_task.done():
                    if probe():
                        raise BoundedCollectiveShutdown("cohort shutdown during boundary pending load")
                    if spins < 4096:
                        spins += 1
                    else:
                        time.sleep(0.0005)
                pending_async_task.result()
            if not bounded_barrier(device=ctx.facts.device, probe=probe):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary pending load barrier")
        return _finalize_async_load_minimal(
            pending_async_task,
            pending_load_uuids,
            pending_load_local_indices,
            pending_load_global_ids,
            decode_uuids,
            batch,
            gpu_manager,
        )

    # ---- Capacity and layout ----

    def _destroy_gpu_paged_kv_cache(
        self,
        *,
        rank: int,
        pool: Any,
        empty_cuda_cache: bool = False,
        keep_buffers: bool = False,
    ) -> None:
        """Destroy the GPU paged KV cache manager if it is present.

        With ``keep_buffers`` the manager only drops every sequence; its KV
        pools and CUDA-graph page-table storage stay at their addresses.
        """
        _abort_kda = globals().get("abort_pending_kda_restores")
        if callable(_abort_kda):
            _abort_kda()
        state = self._require_kv_state()
        manager = state.gpu_paged_kv_cache_manager
        if manager is None:
            return

        # DIAGNOSTIC: Log state before destruction for KV corruption investigation
        if pool is not None:
            seqs_with_gpu_alloc = []
            for seq in pool:
                if seq.gpu_pages_allocated > 0 or seq.had_initial_gpu_reservation:
                    seqs_with_gpu_alloc.append({
                        'uuid': seq.uuid[:8],
                        'global_idx': seq.global_idx,
                        'status': seq.status.name,
                        'gpu_pages_allocated': seq.gpu_pages_allocated,
                        'had_initial_gpu_reservation': seq.had_initial_gpu_reservation,
                        'current_context_length': seq.current_context_length,
                        'decoded_length': seq.decoded_length,
                    })
            if seqs_with_gpu_alloc and BATCHGEN_CB_DEBUG:
                logging.debug(
                    f"Rank {rank}: _destroy_gpu_paged_kv_cache called with "
                    f"{len(seqs_with_gpu_alloc)} sequences having GPU allocation state. "
                    f"First 5: {seqs_with_gpu_alloc[:5]}"
                )

        if keep_buffers:
            manager.reset_allocations()
        else:
            manager.destroy(empty_cuda_cache=empty_cuda_cache)

        # FIX Bug 2: Clear tracking set when GPU KV is destroyed
        state.sequences_with_gpu_kv.drop_all()

        # CRITICAL FIX: Reset GPU allocation state for ALL non-completed sequences
        # Without this, sequences retain stale had_initial_gpu_reservation=True,
        # causing them to get insufficient GPU buffer on resume after prefill interruption
        if pool is not None:
            reset_count = 0
            for seq in pool:
                if seq.status != SequenceStatus.COMPLETED:
                    if seq.gpu_pages_allocated > 0 or seq.had_initial_gpu_reservation:
                        if BATCHGEN_CB_DEBUG:
                            logging.debug(
                                f"Rank {rank}: Resetting GPU state for {seq.uuid[:8]} "
                                f"(status={seq.status.name}, gpu_pages={seq.gpu_pages_allocated}, "
                                f"had_initial={seq.had_initial_gpu_reservation})"
                            )
                        seq.reset_gpu_allocation()
                        reset_count += 1
            if reset_count > 0:
                logging.info(
                    f"Rank {rank}: Reset GPU allocation state for {reset_count} sequences"
                )

    def _verify_deployment_max_model_len(
        self,
        pool_gb: float,
        *,
        rank: int,
        local_rank: int,
        world_size: int,
        local_world_size: int,
        huggingface_ckpt_name: str,
        kv_dtype: str = "bfloat16",
        model_context_length: Optional[int],
        args: Any,
        traj: Any,
        decode_attn_tp_size: int,
        ctx: DecodePhaseContext,
        decode_kv_shard: str = "replicated",
    ) -> int:
        """Collect every region before allocating GPU pages or publishing L."""
        from batchgen.kv_cache.host_kv_mananger_config import (
            _resolve_indexer_profile,
            _resolve_profile,
            is_dsa_model,
        )

        state = self._require_kv_state()
        profiles = [_resolve_profile(huggingface_ckpt_name, kv_dtype=kv_dtype)]
        def _kv_ownership_for(kv_config):
            if decode_kv_shard != KV_CONTEXT_PARALLEL:
                if decode_kv_shard != KV_REPLICATED:
                    raise ValueError(
                        f"unknown decode kv_shard {decode_kv_shard!r}"
                    )
                return None, None
            group = int(decode_attn_tp_size)
            ownership = KVOwnership(
                group_size=group, interleave=int(kv_config.page_size_tokens)
            )
            return ownership, int(rank) % group

        if is_dsa_model(huggingface_ckpt_name):
            profiles.append(_resolve_indexer_profile(huggingface_ckpt_name))
        page_bytes = [p.bytes_per_page() * p.num_layers for p in profiles]
        # This is the same split used by _initialize_gpu_kv_manager_fixed_size:
        # all regions have equal page counts, each page spans its physical layers.
        gpu_pages = max(0, int(pool_gb * (1024 ** 3))) // sum(page_bytes)
        node = node_of_rank(rank, local_world_size)
        capacities = []
        host_views = self._host_views_by_group(ctx)
        gpu_shards = (
            int(decode_attn_tp_size)
            if decode_kv_shard == KV_CONTEXT_PARALLEL
            else 1
        )
        for region, (profile, size) in enumerate(zip(profiles, page_bytes)):
            capacities.append(SequenceLengthCapacity(
                "GPU KV", str(region), node, rank,
                profile.page_size, size, gpu_pages,
                shards=gpu_shards,
            ))
            if local_rank == 0:
                capacities.append(SequenceLengthCapacity(
                    "host KV", str(region), node, rank,
                    profile.page_size, size,
                    int(host_views[region].get_stats().num_total_pages),
                    copies=decode_attn_tp_size,
                ))
        if local_rank == 0:
            book = traj.trajectory_book
            capacities.append(SequenceLengthCapacity(
                "input IDs", "trajectory", node, rank,
                book.page_tokens, book.page_tokens * QueryBook.TOKEN_BYTES, book.page_count,
            ))
        all_capacities = [None] * world_size
        dist.all_gather_object(all_capacities, capacities)
        length = verify_max_model_len(
            model_context_length,
            [capacity for rank_capacities in all_capacities for capacity in rank_capacities],
            auto_fit=(
                getattr(args, "max_model_len", None) == -1
                and not state.deployment_length_verified
            ),
        )
        state.verify_deployment_length(True)
        return length

    # ---- Watermark, host capacity and kv migration ----

    def _check_host_kv_watermark_trigger(
        self,
        *,
        rank: int,
        local_rank: int,
        world_size: int,
        enable_decode_preemption: bool,
        enable_host_kv_eviction: bool,
        host_kv_watermark: int,
        pool: Any,
        ctx: Optional[DecodePhaseContext] = None,
        _get_host_kv_utilization: Optional[Callable[[], Dict[str, int]]] = None,
        _credit_reclaimable_prefix_pages: Optional[Callable[
            [Dict[str, int]], Dict[str, int]
        ]] = None,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
        device: Optional[object] = None,
    ) -> bool:
        """Check if any node exceeds host KV free page watermark.

        Watermark = 70% FREE (underutilized).
        Only checks if this rank is local_rank 0 (one check per node).

        The aggregate+threshold decision is delegated to
        ``KVCacheManager.plan_watermark_trigger``; the NCCL gather and the
        apply (store stats + logs) stay here.

        Returns:
            True if should interrupt decode and switch to prefill
        """
        state = self._require_kv_state()
        if not enable_decode_preemption:
            return False

        # Only local_rank 0 reports (one per node)
        if local_rank == 0:
            if ctx is not None:
                local_stats = self._credit_reclaimable_prefix_pages(
                    ctx, self._get_host_kv_utilization(ctx)
                )
            else:
                # The admission boundary supplies its own stats providers.
                if _get_host_kv_utilization is None or _credit_reclaimable_prefix_pages is None:
                    raise ValueError("watermark check requires a context or both stats providers")
                local_stats = _credit_reclaimable_prefix_pages(_get_host_kv_utilization())
        else:
            local_stats = None

        # Gather stats from all local_rank 0 representatives (NCCL side effect)
        all_stats = [None] * world_size
        from batchgen.worker.bounded_collective import (
            bounded_all_gather_object,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary host KV watermark", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        if probe is None:
            _gloo_fn = globals().get("_get_kv_preflight_gloo_group")
            _gloo_group = _gloo_fn(world_size) if _gloo_fn is not None else None
            _gloo_tensor_ok = (
                _gloo_group is not None
                and callable(getattr(dist, "all_gather", None))
            )
            _cuda_tensor_ok = (
                not _gloo_tensor_ok
                and callable(getattr(dist, "all_gather_into_tensor", None))
                and callable(getattr(dist, "is_initialized", None))
                and dist.is_initialized()
                and callable(getattr(torch.cuda, "is_available", None))
                and torch.cuda.is_available()
            )
            if _gloo_tensor_ok or _cuda_tensor_ok:
                _vec_kwargs = (
                    {"dtype": torch.int64}
                    if _gloo_tensor_ok
                    else {
                        "dtype": torch.int64,
                        "device": torch.device("cuda", torch.cuda.current_device()),
                    }
                )
                if local_stats is not None:
                    _local_vec = torch.tensor(
                        [
                            1,
                            int(local_stats.get("node_id", 0)),
                            int(local_stats.get("num_used_pages", 0)),
                            int(local_stats.get("num_total_pages", 0)),
                            int(local_stats.get("num_free_pages", 0)),
                            int(local_stats.get("free_percent", 0)),
                        ],
                        **_vec_kwargs,
                    )
                else:
                    _local_vec = torch.zeros(6, **_vec_kwargs)
                if _gloo_tensor_ok:
                    _gathered_list = [
                        torch.zeros(6, dtype=torch.int64)
                        for _ in range(world_size)
                    ]
                    dist.all_gather(_gathered_list, _local_vec, group=_gloo_group)
                    _rows = [r.tolist() for r in _gathered_list]
                else:
                    _gathered_vec = torch.empty((world_size, 6), **_vec_kwargs)
                    dist.all_gather_into_tensor(_gathered_vec, _local_vec)
                    _rows = _gathered_vec.tolist()
                node_stats = [
                    {
                        "node_id": int(r[1]),
                        "num_used_pages": int(r[2]),
                        "num_total_pages": int(r[3]),
                        "num_free_pages": int(r[4]),
                        "free_percent": int(r[5]),
                    }
                    for r in _rows
                    if r[0] != 0
                ]
            else:
                if _gloo_group is not None:
                    dist.all_gather_object(all_stats, local_stats, group=_gloo_group)
                else:
                    dist.all_gather_object(all_stats, local_stats)
                node_stats = [s for s in all_stats if s is not None]
        else:
            if device is None:
                raise ValueError("bounded watermark gather requires a communication device")
            completed, all_stats = bounded_all_gather_object(
                local_stats, world_size=world_size, device=device, probe=probe,
            )
            if not completed:
                raise BoundedCollectiveShutdown("cohort shutdown during boundary watermark gather")
            node_stats = [s for s in all_stats if s is not None]

        if not node_stats:
            return False

        # Decide: aggregate + threshold. NCCL gather + apply stay here.
        req = self._make_watermark_trigger_request(
            node_stats,
            host_kv_watermark=host_kv_watermark,
            enable_host_kv_eviction=enable_host_kv_eviction,
            pool=pool,
            deferred_free_pages_floor=state.watermark_deferral_free_pages,
        )
        plan = KVCacheManager.plan_watermark_trigger(req)

        should_trigger = plan.should_trigger
        max_free_percent = plan.max_free_percent

        # Apply the plan: store aggregated stats + log (rank 0 only).
        if rank == 0:
            gs = plan.global_stats
            state.set_host_kv_page_stats({
                'used': gs.used,
                'total': gs.total,
                'free_percent': gs.free_percent,
                'num_nodes': gs.num_nodes,
            })

            if should_trigger:
                logging.info(
                    f"[Host KV Cache] PREFILL TRIGGER: max_node_free={max_free_percent}% > {host_kv_watermark}%, "
                    f"queued_sequences={len(pool.get_sequences_by_status(SequenceStatus.QUEUEING))}"
                )
                for s in node_stats:
                    logging.info(
                        f"[Host KV Cache]   Node {s['node_id']}: {s['num_used_pages']}/{s['num_total_pages']} "
                        f"pages ({100-s['free_percent']}% used, {s['free_percent']}% free)"
                    )
            elif plan.suppressed_by_deferral:
                total_free_pages = sum(int(s["num_free_pages"]) for s in node_stats)
                logging.debug(
                    "[Host KV Cache] Watermark trigger suppressed until decode "
                    "frees Host KV pages beyond deferred floor "
                    "(total_free_pages=%d <= floor=%s, max_node_free=%s%% > %d%%)",
                    total_free_pages,
                    state.watermark_deferral_free_pages,
                    max_free_percent,
                    host_kv_watermark,
                )
        else:
            # Log summary even when not triggering (every 10th check to avoid spam)
            counter = state.record_watermark_check()
            if counter % 10 == 0:
                logging.debug(
                    f"[Host KV Cache] Check #{counter}: max_free={max_free_percent}%, "
                    f"threshold={host_kv_watermark}%, has_queued={req.has_queued}, trigger={should_trigger}"
                )

        return should_trigger

    def _make_migration_plan_request(self, ctx, node_stats: dict) -> MigrationPlanRequest:
        """Enumerate PREFILLED / ON_HOLD candidates the planner consumes.

        Mirrors the legacy candidate pool: every PREFILLED / ON_HOLD sequence
        across all ranks, snapshotted with the metadata the greedy planner
        reads. Status is stable during one planning round, so this static
        pre-gather reproduces the legacy lazy enumeration (both sort by
        ``global_idx``).
        """
        candidates = []
        for rank in range(ctx.facts.world_size):
            for status in (SequenceStatus.PREFILLED, SequenceStatus.ON_HOLD):
                for uuid in ctx.sched.pool.get_sequences_for_rank_with_status(rank, status):
                    seq = ctx.sched.pool.get_sequence(uuid)
                    if seq is None:
                        continue
                    candidates.append(MigrationCandidate(
                        uuid=uuid,
                        assigned_rank=seq.assigned_rank,
                        global_idx=seq.global_idx,
                        kv_token_budget=seq.kv_token_budget,
                        host_pages_allocated=seq.host_pages_allocated,
                    ))
        return MigrationPlanRequest(
            node_stats=node_stats,
            candidates=tuple(candidates),
            num_gpus_per_node=ctx.facts.local_world_size,
            world_size=ctx.facts.world_size,
        )

    def _get_effective_chunk_size(self, ctx) -> int:
        """Return the current host KV chunk size, considering adaptive sizing.

        The value is worker-wide; every consumer bounds it by the sequence's
        own ``kv_token_budget`` (``compute_prefill_host_reservation`` for the
        initial reservation, ``SequenceEntry.get_host_growth_pages`` for
        growth), so a short sequence never reserves past its budget. Capping it
        by the worker-wide ``max_decoding_length`` instead would size every
        later pool-mode batch by the first batch's budget. The result is always
        rounded up to a boundary of the resolved model page size.
        """
        if ctx.chunk_sizer is not None:
            chunk = ctx.chunk_sizer.get_chunk_size()
        else:
            chunk = ctx.facts.host_kv_chunk_size
        # Clamp + page rounding: single definition in kv_plan.
        return effective_chunk_size(
            chunk,
            max_step_tokens=getattr(ctx.facts, "max_step_tokens", 1),
            page_size=ctx.facts.page_size,
        )

    def _prefill_host_reservation_plan(
        self, ctx, prefill_uuids: List[str], *,
        _owns_host_kv: Callable[[object], bool],
    ) -> Tuple[Dict[str, Tuple[int, int]], List[Tuple[str, int]]]:
        """Build the immutable host reservation plan for a prefill wave.

        The selector and allocator share this exact page formula.  The returned
        owner list contains one entry per physical host-KV allocation: the host
        pool is node-shared, so TP replicas must not allocate the same sequence
        more than once.

        The host-KV ownership predicate arrives as an injected collaborator:
        it is the rank-context rule the worker publishes, and the same
        predicate decides host ownership everywhere else in admission.
        """
        chunk_size = self._get_effective_chunk_size(ctx)
        reservations: Dict[str, Tuple[int, int]] = {}
        owner_requests: List[Tuple[str, int]] = []
        for uuid in prefill_uuids:
            seq = ctx.sched.pool.get_sequence(uuid)
            if seq is None:
                raise RuntimeError(
                    f"Rank {ctx.facts.rank}: prefill reservation references unknown {uuid}"
                )
            pages, tokens = compute_prefill_host_reservation(
                prompt_length=seq.prompt_length,
                kv_token_budget=seq.kv_token_budget,
                page_size=seq.PAGE_SIZE,
                chunk_size=chunk_size,
                max_step_tokens=ctx.facts.max_step_tokens,
                crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
            )
            reservations[uuid] = (pages, tokens)
            if _owns_host_kv(seq):
                private_tokens = tokens
                state = (
                    ctx.sched.prefix.prefix_sequence_states.get(seq.global_idx)
                    if ctx.facts.enable_prefix_cache
                    else None
                )
                if state is not None and state.attached_tokens:
                    # Attached prefix pages already sit in the Host pool; the
                    # owner allocates only the private remainder. Metadata
                    # still commits the TOTAL capacity below. Raising here
                    # (before the capacity collective) rejects the wave on
                    # every rank.
                    private_pages = host_owned_pages_after_sharing(
                        chain_pages=pages,
                        shared_pages=state.attached_tokens // seq.PAGE_SIZE,
                        sequence_id=seq.global_idx,
                        where="prefill reservation plan",
                    )
                    private_tokens = private_pages * seq.PAGE_SIZE
                owner_requests.append((uuid, private_tokens))
        return reservations, owner_requests

    def _plan_kv_migration(self, ctx: DecodePhaseContext) -> List[MigrationOp]:
        """Plan sequence migrations to rebalance host KV across nodes.

        Gathers per-node host-KV stats (NCCL) then delegates the greedy
        rebalance decision; the NCCL migration execution is applied by the
        caller (``_rebalance_host_kv``).

        Returns:
            List of MigrationOp objects describing planned migrations.
        """
        state = self._require_kv_state()
        # Unified resident TP (G>1): a sequence is physically owned by ALL G
        # ranks of its decode_dp_group, so the legacy planner/executor -- which
        # keys from_rank/to_rank and the local-map update on the SINGLE
        # ``assigned_rank`` -- targets a rank that may hold no HostKVPageTable
        # registration at all (IndexError), and a correct move would have to
        # carry the replicated query-book / KDA / local-map state across all G
        # ranks, which this executor does not implement. Decode-group admission
        # already balances host KV across groups, so fail safe: no migrations,
        # BEFORE any Gloo group creation or NCCL execution. G==1 is unchanged.
        G = ctx.facts.attn_tp_size
        if G > 1:
            if not state.logged_migration_skip_tp and ctx.facts.rank == 0:
                logging.info(
                    f"MIGRATION: attn_tp_size={G} (>1): decode-group admission owns "
                    f"host-KV balancing; skipping legacy single-rank migration"
                )
                state.set_migration_skip_tp(True)
            return []

        # Gather host KV stats from all local_rank 0 (NCCL side effect)
        if ctx.facts.local_rank == 0:
            local_stats = self._get_host_kv_utilization(ctx)
        else:
            local_stats = None

        all_stats = [None] * ctx.facts.world_size
        dist.all_gather_object(all_stats, local_stats)
        node_stats = {s['node_id']: s for s in all_stats if s is not None}

        if len(node_stats) <= 1:
            # Only one node, no migration needed
            if ctx.facts.rank == 0:
                logging.info("MIGRATION: Single node detected, skipping rebalancing")
            return []

        migrations = KVCacheManager.plan_kv_migration(
            self._make_migration_plan_request(ctx, node_stats)
        )
        if ctx.facts.rank == 0:
            if migrations:
                logging.info(f"MIGRATION: Planned {len(migrations)} sequence migrations")
                for i, mig in enumerate(migrations[:5]):  # Log first 5
                    logging.info(
                        f"MIGRATION:   #{i+1}: seq {mig.uuid[:8]}... "
                        f"rank {mig.from_rank} -> {mig.to_rank} ({mig.pages} pages)"
                    )
                if len(migrations) > 5:
                    logging.info(f"MIGRATION:   ... and {len(migrations)-5} more")
            else:
                logging.info("MIGRATION: No migrations needed after planning")
        return migrations

    def _execute_kv_migrations_parallel(
        self, ctx, migrations: List[MigrationOp], *,
        _get_or_create_gloo_group: Callable[[], object],
    ) -> None:
        """Execute multiple KV migrations in parallel to utilize all network cards.

        Groups migrations by independent rank pairs and executes them concurrently.
        All ranks participate - those not involved in a particular migration round
        call barrier to stay synchronized.

        Args:
            migrations: List of MigrationOp objects describing migrations to execute.
        """
        if not migrations:
            return

        # CRITICAL: Create Gloo group BEFORE migrations start.
        # dist.new_group() is a COLLECTIVE operation - ALL ranks must call it together.
        # We create it here so all ranks participate, not just sender/receiver.
        _get_or_create_gloo_group()
        dist.barrier()  # Ensure all ranks have created the group

        # Group migrations into parallel rounds
        # Each round contains migrations that can execute concurrently (no shared ranks)
        rounds = self._group_migrations_for_parallel_execution(ctx, migrations)

        if ctx.facts.rank == 0:
            logging.info(f"MIGRATION: Executing {len(migrations)} migrations in {len(rounds)} parallel rounds")

        for round_idx, round_migrations in enumerate(rounds):
            if ctx.facts.rank == 0:
                logging.info(f"MIGRATION: Round {round_idx+1}/{len(rounds)}: {len(round_migrations)} parallel migrations")

            # Execute migration if participating, otherwise just sync tensor shape info
            my_migration = None
            for mig in round_migrations:
                if ctx.facts.rank == mig.from_rank or ctx.facts.rank == mig.to_rank:
                    my_migration = mig
                    break

            if my_migration is not None:
                # Verify sequence exists and is in expected state before migration
                seq = ctx.sched.pool.get_sequence(my_migration.uuid)
                if seq is None:
                    logging.error(f"MIGRATION: Rank {ctx.facts.rank}: SKIP migration - seq {my_migration.uuid[:8]}... not found!")
                else:
                    if BATCHGEN_CB_DEBUG:
                        logging.debug(
                            f"MIGRATION: Rank {ctx.facts.rank}: Executing migration for {my_migration.uuid[:8]}... "
                            f"(global_idx={seq.global_idx}, status={seq.status}, assigned_rank={seq.assigned_rank})"
                        )
                    self._execute_single_kv_migration(
                        ctx, _get_or_create_gloo_group=_get_or_create_gloo_group,
                        uuid=my_migration.uuid,
                        from_rank=my_migration.from_rank,
                        to_rank=my_migration.to_rank
                    )

            # Barrier after each round to ensure all transfers in this round complete
            dist.barrier()

        if ctx.facts.rank == 0:
            logging.info(f"MIGRATION: All {len(rounds)} parallel rounds completed")

    def _group_migrations_for_parallel_execution(self, ctx, migrations: List[MigrationOp]) -> List[List[MigrationOp]]:
        """Group migrations into conflict-free parallel rounds.

        Delegates to ``HostKVRebalancer``; the NCCL execution of the rounds
        stays in ``_execute_kv_migrations_parallel``.
        """
        return HostKVRebalancer.group_migrations_for_parallel_execution(
            migrations, ctx.facts.local_world_size
        )

    def _execute_single_kv_migration(
        self, ctx, uuid: str, from_rank: int, to_rank: int, *,
        _get_or_create_gloo_group: Callable[[], object],
    ) -> None:
        """Migrate KV cache for one sequence from source to dest rank.

        Migration path: Direct host-to-host copy via network (no GPU staging)
        Uses PyTorch distributed send/recv on CPU tensors for efficient inter-node transfer.

        Args:
            uuid: Sequence UUID to migrate
            from_rank: Source rank (current owner)
            to_rank: Destination rank (new owner)
        """
        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )

        state = self._require_kv_state()
        seq = ctx.sched.pool.get_sequence(uuid)
        if seq is None:
            logging.error(f"Rank {ctx.facts.rank}: Cannot migrate {uuid[:8]}... - sequence not found")
            return

        global_idx = seq.global_idx
        pages_needed = seq.host_pages_allocated
        if pages_needed <= 0:
            logging.error(f"Rank {ctx.facts.rank}: Cannot migrate {uuid[:8]}... - no host pages allocated")
            return

        # Migration reads/writes each cache directly because the coordinator only
        # wraps lifecycle operations.  Registration, allocation, and release still
        # go through that coordinator so DSA cannot split its two page tables.
        lifecycle_view = ctx.host_view
        if lifecycle_view is None:
            lifecycle_view = ctx.core_engine.host_paged_kv_worker_view
        if isinstance(lifecycle_view, DualHostKVCoordinator):
            worker_view = lifecycle_view.primary
            aux_view = lifecycle_view.auxiliary
        else:
            worker_view = lifecycle_view
            aux_view = ctx.host_view_aux

        if ctx.facts.rank == from_rank:
            # ===== SOURCE RANK: Read host KV directly to CPU, send via Gloo =====
            # No GPU staging needed — uses C++ ReadSequenceKVToCPU (memcpy from shared memory)
            t0 = time.perf_counter()
            logging.info(
                f"[MIGRATION] Rank {ctx.facts.rank}: Send {uuid[:8]}... → rank {to_rank} "
                f"({pages_needed} pages, direct host→CPU)"
            )

            k_cpu, v_cpu = worker_view.read_sequence_kv_to_cpu(global_idx)
            k_cpu_aux = aux_view.read_sequence_kv_to_cpu(global_idx)[0] if aux_view is not None else None
            t_read = time.perf_counter()
            logging.debug(
                f"MIGRATION: Rank {ctx.facts.rank}: Host→CPU read: {(t_read-t0)*1000:.1f}ms, "
                f"k_shape={list(k_cpu.shape)}"
            )

            # Snapshot the trajectory before releasing any source-side resources.
            # The destination must acknowledge restoring this exact payload before
            # the source allocator gives its pages back.
            if ctx.sched.trajectories.trajectory_book is None or not ctx.sched.trajectories.trajectory_book.has_sequence(uuid):
                raise QueryBookPoolCapacityError(
                    f"Rank {ctx.facts.rank}: migration source has no trajectory slot for {uuid[:8]}"
                )
            trajectory = ctx.sched.trajectories.tokens(seq, dtype=torch.int32).contiguous()
            trajectory_slot = ctx.sched.trajectories.slot_for_sequence(seq)
            turn_payload = ctx.sched.trajectories.trajectory_book.turns_payload(trajectory_slot).contiguous()
            header = torch.tensor(
                [1, trajectory.numel(), seq.prompt_length, seq.decoded_length, turn_payload.shape[0]],
                dtype=torch.int64,
            )

            # Send via Gloo backend
            gloo_group = _get_or_create_gloo_group()
            dist.send(tensor=k_cpu.contiguous(), dst=to_rank, group=gloo_group)
            if v_cpu.numel() > 0:
                dist.send(tensor=v_cpu.contiguous(), dst=to_rank, group=gloo_group)
            if k_cpu_aux is not None:
                dist.send(tensor=k_cpu_aux.contiguous(), dst=to_rank, group=gloo_group)
            t_send = time.perf_counter()
            if BATCHGEN_CB_DEBUG:
                logging.debug(f"MIGRATION: Rank {ctx.facts.rank}: Gloo send: {(t_send-t_read)*1000:.1f}ms")
            dist.send(tensor=header, dst=to_rank, group=gloo_group)
            dist.send(tensor=trajectory, dst=to_rank, group=gloo_group)
            dist.send(tensor=turn_payload, dst=to_rank, group=gloo_group)
            # Free host KV pages only after the complete source payload is sent.
            # The destination restores the trajectory before the migration barrier
            # permits source-slot release.
            lifecycle_view.release_sequence_pages([global_idx])
            self._release_prefix_cache_attachments(ctx, [global_idx])
            if BATCHGEN_CB_DEBUG:
                logging.debug(
                    f"MIGRATION: Rank {ctx.facts.rank}: Sent trajectory for {uuid[:8]} "
                    f"({trajectory.numel()} tokens)"
                )

            t_total = time.perf_counter()
            if BATCHGEN_CB_DEBUG:
                logging.debug(
                    f"MIGRATION: Rank {ctx.facts.rank}: Sent {uuid[:8]}... "
                    f"in {(t_total-t0)*1000:.1f}ms"
                )
        elif ctx.facts.rank == to_rank:
            # ===== DEST RANK: Receive via Gloo, write directly to host KV =====
            t0 = time.perf_counter()
            logging.info(
                f"[MIGRATION] Rank {ctx.facts.rank}: Recv {uuid[:8]}... ← rank {from_rank} "
                f"({pages_needed} pages, direct CPU→host)"
            )
            gloo_group = _get_or_create_gloo_group()

            # Allocate host KV pages for the incoming sequence (mirror aux for DSA)
            tokens_needed = pages_needed * SequenceEntry.PAGE_SIZE
            lifecycle_view.register_sequences([global_idx])
            lifecycle_view.allocate_pages_for_sequences([(global_idx, tokens_needed)])

            # Read empty pages to get a tensor with correct shape/dtype for recv buffer.
            # Both nodes have identical host KV config, so shape matches source's output.
            k_recv, v_recv = worker_view.read_sequence_kv_to_cpu(global_idx)
            dist.recv(tensor=k_recv, src=from_rank, group=gloo_group)
            if v_recv.numel() > 0:
                dist.recv(tensor=v_recv, src=from_rank, group=gloo_group)

            # Write received data to host pages
            worker_view.write_sequence_kv_from_cpu(
                global_idx, k_recv, v_recv if v_recv.numel() > 0 else None
            )

            # Mirror aux KV: recv aux K and write into aux host pages.
            if aux_view is not None:
                k_recv_aux = aux_view.read_sequence_kv_to_cpu(global_idx)[0]
                dist.recv(tensor=k_recv_aux, src=from_rank, group=gloo_group)
                aux_view.write_sequence_kv_from_cpu(global_idx, k_recv_aux, None)
            logging.info(
                f"MIGRATION: Rank {ctx.facts.rank}: Recv+write {uuid[:8]}... "
                f"in {(time.perf_counter()-t0)*1000:.1f}ms"
            )

            # Receive and restore the complete trajectory into the reservation
            # admission made for this UUID on every rank of every node. Migration
            # moves token content only; it never binds or releases a reservation,
            # so the allocators of all ranks sharing this node's store stay equal.
            header = torch.empty(5, dtype=torch.int64)
            dist.recv(tensor=header, src=from_rank, group=gloo_group)
            version, trajectory_length, prompt_length, decoded_length, turn_count = [
                int(value) for value in header.tolist()
            ]
            if version != 1 or trajectory_length < 0 or turn_count < 0:
                raise RuntimeError(
                    f"Rank {ctx.facts.rank}: invalid trajectory migration header for {uuid[:8]}: "
                    f"version={version} length={trajectory_length} turns={turn_count}"
                )
            trajectory_recv = torch.empty(trajectory_length, dtype=torch.int32)
            dist.recv(tensor=trajectory_recv, src=from_rank, group=gloo_group)
            turn_payload = torch.empty((turn_count, 6), dtype=torch.int64)
            dist.recv(tensor=turn_payload, src=from_rank, group=gloo_group)
            turns = QueryBook.turns_from_payload(turn_payload)
            if ctx.sched.trajectories.trajectory_book is None:
                raise QueryBookPoolCapacityError(
                    f"Rank {ctx.facts.rank}: trajectory book is unavailable during migration"
                )
            if not ctx.sched.trajectories.trajectory_book.has_sequence(uuid):
                raise QueryBookPoolCapacityError(
                    f"Rank {ctx.facts.rank}: migration destination has no admission "
                    f"reservation for {uuid[:8]}"
                )
            destination_slot = ctx.sched.trajectories.trajectory_book.slot_for(uuid)
            ctx.sched.trajectories.trajectory_book.restore(
                destination_slot,
                trajectory_recv,
                prompt_length=prompt_length,
                decoded_length=decoded_length,
                turns=turns,
            )
            seq.assign_buffer_slot(destination_slot)

            state.record_migration_receive(
                uuid,
                {
                    'trajectory': trajectory_recv,
                    'prompt_length': prompt_length,
                    'decoded_length': decoded_length,
                    'turns': turns,
                    'restored': True,
                    'slot': destination_slot,
                    'kv_token_budget': seq.kv_token_budget,
                },
            )

            t_total = time.perf_counter()
            logging.debug(
                f"MIGRATION: Rank {ctx.facts.rank}: Recvd {uuid[:8]}... "
                f"in {(t_total-t0)*1000:.1f}ms"
            )

    def _rebalance_host_kv(
        self, ctx, enable_decode_preemption: bool, query_book, *,
        _get_or_create_gloo_group: Callable[[], object],
        _sync_sequence_metadata: Callable[[List[str]], None],
        _bump_decode_row_epoch: Callable[[], int],
    ) -> None:
        """Rebalance host KV cache by migrating sequences between nodes.

        Called during _config_prefill_for_batch() before assigning new sequences.
        This orchestrates the full rebalancing process:
        1. Plan migrations (deterministic across all ranks)
        2. Execute all migrations (NCCL transfers)
        3. Barrier to ensure all transfers complete
        4. Update sequence ownership metadata
        5. Barrier to ensure metadata consistency
        """
        state = self._require_kv_state()
        if not enable_decode_preemption:
            return

        rebalance_start = time.perf_counter()
        if ctx.facts.rank == 0:
            logging.info("REBALANCE: Starting host KV rebalancing")

        # Plan migrations (all ranks compute same plan deterministically)
        migrations = self._plan_kv_migration(ctx)

        if not migrations:
            if ctx.facts.rank == 0:
                logging.info("REBALANCE: No migrations needed, host KV already balanced")
            return

        # Log migration summary
        if ctx.facts.rank == 0:
            total_pages = sum(m.pages for m in migrations)
            logging.info(
                f"REBALANCE: Executing {len(migrations)} migrations "
                f"({total_pages} total pages, ~{total_pages * 64} tokens)"
            )

        # STEP 1: Execute all migrations in parallel (host-to-host transfers)
        # Parallel execution utilizes all network cards by having multiple rank pairs
        # communicate simultaneously
        migration_start = time.perf_counter()
        self._execute_kv_migrations_parallel(
            ctx, migrations, _get_or_create_gloo_group=_get_or_create_gloo_group,
        )
        migration_end = time.perf_counter()
        # Trajectory reservations are not touched here: every rank of every node
        # keeps the reservation admission made until completion or rejection
        # releases it everywhere, so re-entry finds it on every rank and the
        # allocators sharing one node store never diverge.
        if ctx.facts.rank == 0:
            logging.info(
                f"REBALANCE: All migrations completed in {(migration_end-migration_start)*1000:.1f}ms "
                f"({(migration_end-migration_start)*1000/len(migrations):.1f}ms per migration avg)"
            )

        # STEP 2: Update sequence ownership metadata and local mappings
        # CRITICAL: All ranks must update global_batch consistently
        # MUST use assign_rank() to update both seq.assigned_rank AND _rank_index
        for mig in migrations:
            uuid = mig.uuid
            new_rank = mig.to_rank

            # CRITICAL FIX: Use assign_rank() instead of direct assignment!
            # Direct assignment (seq.assigned_rank = x) only updates the attribute.
            # assign_rank() also updates the _rank_index which is used by
            # get_sequences_for_rank_with_status() - without this, the index
            # becomes inconsistent and causes cross-rank state divergence.
            try:
                seq_for_log = ctx.sched.pool.get_sequence(uuid)
                if seq_for_log:
                    old_rank = seq_for_log.assigned_rank
                    if old_rank == ctx.facts.rank:
                        seq_for_log.log_event(SeqEvent.MIGRATE_SEND, ctx.facts.rank,
                            f"to_rank={new_rank}")
                    elif new_rank == ctx.facts.rank:
                        seq_for_log.log_event(SeqEvent.MIGRATE_RECV, ctx.facts.rank,
                            f"from_rank={old_rank}")
                ctx.sched.pool.assign_rank(uuid, new_rank)
            except KeyError:
                logging.error(f"Rank {ctx.facts.rank}: Cannot update ownership for {uuid[:8]}... - sequence not found")
                continue

            # IMPORTANT: Don't change sequence status - it remains PREFILLED or ON_HOLD
            # The sequence is still valid, just owned by a different rank now

            # Update host KV tracking to match actual allocation on dest.
            # All ranks execute this (migration list is deterministic), keeping fields consistent.
            seq = ctx.sched.pool.get_sequence(uuid)
            if seq is not None:
                # Dest allocates all host_pages into the sequence's own chain.
                seq.commit_host_reservation(
                    mig.host_pages,
                    mig.host_pages * ctx.facts.page_size,
                    mig.host_pages,
                )

        # Barrier to ensure all ranks have updated global_batch
        dist.barrier()

        # CRITICAL FIX: Sync sequence metadata BEFORE updating local mappings!
        # At this point:
        # - SEND side still has migrated sequences in _uuid_to_local_map (will report correct state)
        # - RECV side does NOT have them in _uuid_to_local_map yet (will receive and update)
        # If we sync AFTER updating local mappings, RECV side would skip updating because
        # uuid would be in its _uuid_to_local_map, but its state is stale!
        migrated_uuids = [m.uuid for m in migrations]
        if migrated_uuids:
            _sync_sequence_metadata(migrated_uuids)
            logging.info(
                f"Rank {ctx.facts.rank}: REBALANCE: Synced metadata for {len(migrated_uuids)} sequences "
                f"BEFORE local mapping update (SEND side still owns them)"
            )

        # Barrier to ensure all ranks have synced metadata
        dist.barrier()

        # STEP 3: Update local mappings (rank-specific, after global metadata is consistent)
        for mig in migrations:
            old_rank = mig.from_rank
            new_rank = mig.to_rank
            uuid = mig.uuid

            # Update local mappings on source rank (remove)
            if ctx.facts.rank == old_rank:
                # The owner helper unbinds both slot directions, returns the
                # slot to the free list for O(1) reuse, and drops the slot's
                # query-book entry.
                local_idx = release_query_book_slot(
                    uuid, query_book=query_book, table=ctx.sched.seq_table,
                )
                if local_idx is not None:
                    # A remap can leave `batch` byte-identical while changing
                    # which sequence a row resolves to, so row-keyed state must
                    # be invalidated here and not only where `batch` is rebound.
                    _bump_decode_row_epoch()
                    ctx.gpu_resident.drop(uuid)
                    logging.debug(
                        f"Rank {ctx.facts.rank}: [LOCALMAP-POP] migration popped "
                        f"{uuid[:8]} (local_idx={local_idx}, from_rank={old_rank}, "
                        f"to_rank={new_rank})"
                    )

            # Update local mappings on dest rank (add)
            if ctx.facts.rank == new_rank:
                # O(1) allocation: prefer reusing freed indices, otherwise use
                # next available.
                new_local_idx = ctx.sched.seq_table.bind(uuid)
                _bump_decode_row_epoch()
                # Note: Don't add to _sequences_with_gpu_kv - KV is in host, not GPU

                # Trajectory bytes go into the reservation admission made for this
                # UUID; slot numbers are node-local, so look it up by UUID.
                pending = state.pop_pending_migration(uuid)
                if pending is not None:
                    seq = ctx.sched.pool.get_sequence(uuid)
                    if ctx.sched.trajectories.trajectory_book is None:
                        raise QueryBookPoolCapacityError(
                            f"Rank {ctx.facts.rank}: trajectory book unavailable for migration receive {uuid[:8]}"
                        )
                    if not ctx.sched.trajectories.trajectory_book.has_sequence(uuid):
                        raise QueryBookPoolCapacityError(
                            f"Rank {ctx.facts.rank}: migration destination has no admission "
                            f"reservation for {uuid[:8]}"
                        )
                    destination_slot = ctx.sched.trajectories.trajectory_book.slot_for(uuid)
                    logging.info(
                        f"Rank {ctx.facts.rank}: Migration receive {uuid[:8]}: "
                        f"restoring slot={destination_slot}, "
                        f"tokens={pending['trajectory'].numel()}"
                    )
                    if not pending.get('restored', False):
                        ctx.sched.trajectories.trajectory_book.restore(
                            destination_slot,
                            pending['trajectory'],
                            prompt_length=pending['prompt_length'],
                            decoded_length=pending['decoded_length'],
                            turns=pending.get('turns'),
                        )
                    seq.assign_buffer_slot(destination_slot)
                    seq.restore_migrated_lengths(
                        pending['prompt_length'], pending['decoded_length'],
                    )
                    refresh_query_book_entry(
                        uuid, seq,
                        query_book=query_book,
                        local_of=ctx.sched.seq_table.local_of,
                    )
                    logging.debug(f"Rank {ctx.facts.rank}: Created query_book[{new_local_idx}] for migrated {uuid[:8]}...")
                else:
                    logging.error(f"Rank {ctx.facts.rank}: No pending query_book data for migrated {uuid[:8]}...")

                logging.debug(f"Rank {ctx.facts.rank}: Added {uuid[:8]}... to local mappings (new local_idx={new_local_idx})")

        # BARRIER 2: Ensure all local mapping updates are complete across all ranks
        dist.barrier()

        # NOTE: Metadata sync was already done BEFORE local mapping updates (above)
        # At this point, all ranks have consistent metadata for migrated sequences.

        rebalance_end = time.perf_counter()
        if ctx.facts.rank == 0:
            logging.info(
                f"[REBALANCE] Completed: {len(migrations)} sequences migrated "
                f"in {(rebalance_end-rebalance_start)*1000:.1f}ms total"
            )

            # Log final distribution
            if ctx.facts.local_rank == 0:
                final_stats = self._get_host_kv_utilization(ctx)
                logging.info(
                    f"  Node {final_stats['node_id']} final state: "
                    f"{final_stats['num_used_pages']}/{final_stats['num_total_pages']} pages "
                    f"({100-final_stats['free_percent']}% utilized)"
                )

    # ---- Load, eviction, async-load finalize ----

    def _put_sequences_on_hold(
        self, ctx, uuids: List[str], *,
        _sync_sequence_metadata: Callable[[List[str]], None],
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Move IN_DECODE sequences to ON_HOLD, freeing GPU KV but keeping host KV.

        The rank-aligned metadata sync and the closing barrier did not move:
        the sync stays the first thing after the log line and the barrier
        stays the last statement, so every rank still enters both exactly
        once. The sync is an injected collaborator because it is the worker's
        own cross-rank gather, not a state read.
        """
        if not uuids:
            return

        if ctx.facts.rank == 0:
            logging.info(
                f"[WATERMARK] Putting {len(uuids)} sequences ON_HOLD"
            )

        # CRITICAL FIX: Sync sequence metadata BEFORE putting on hold
        # This ensures all ranks have consistent current_context_length values
        # which is essential for correct KV migration validation later
        from batchgen.worker.bounded_collective import (
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary on hold", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if probe is not None else {}
        _sync_sequence_metadata(uuids, **wait_kwargs)

        # Free GPU pages for these sequences
        # CRITICAL FIX: GPU KV manager uses global_idx (not local_idx) as sequence ID
        if ctx.gpu_kv:
            global_seq_ids = []
            for uuid in uuids:
                seq = ctx.sched.pool.get_sequence(uuid)
                if uuid in ctx.sched.seq_table.uuid_to_local:
                    global_seq_ids.append(seq.global_idx)  # Use global_idx, not local_idx!

            if global_seq_ids:
                # Filter to only sequences the GPU manager actually tracks
                mgr = ctx.gpu_kv
                known_ids = [gid for gid in global_seq_ids if gid in mgr._sequences]
                if known_ids:
                    mgr.free_pages_for_sequences(known_ids)
                if len(known_ids) < len(global_seq_ids):
                    unknown = len(global_seq_ids) - len(known_ids)
                    logging.debug(
                        f"Rank {ctx.facts.rank}: Skipped freeing {unknown} sequences not in GPU KV manager"
                    )
                # Also remove from tracking set
                for uuid in uuids:
                    if uuid in ctx.sched.seq_table.uuid_to_local:
                        ctx.gpu_resident.drop(uuid)

        # Update sequence status and reset GPU allocation
        # Resume demand is computed from the current context and step width;
        # the initial-reservation marker no longer selects a buffer size.
        for uuid in uuids:
            seq = ctx.sched.pool.get_sequence(uuid)
            seq.release_gpu_pages()
            seq.log_event(SeqEvent.ON_HOLD, ctx.facts.rank, "trigger=watermark")
        # None of the per-sequence steps above reads a status, so the
        # transitions apply together, in loop order, after them.
        apply_or_raise(ctx.sched.pool, TransitionPlan(
            StatusEdge.CAPACITY_HOLD,
            tuple(Transition(uuid, SequenceStatus.ON_HOLD) for uuid in uuids),
        ))

        if ctx.lifecycle_observer is not None:
            ids = [ctx.sched.pool.get_sequence(u).global_idx for u in uuids
                   if u in ctx.sched.seq_table.uuid_to_local]
            if ids:
                ctx.lifecycle_observer.on_sequences_evicted(ids)
        # Synchronize state across all ranks
        if probe is None:
            dist.barrier()
        elif not bounded_barrier(device=ctx.facts.device, probe=probe):
            raise BoundedCollectiveShutdown("cohort shutdown during boundary on-hold barrier")


    def _try_load_new_sequences(
        self, ctx,
        current_decode_uuids: List[str],
        current_local_indices: List[int],
        *,
        _assign_decode_dp_groups: Callable[[List[object]], None],
        _prepare_decode_batch: Callable[[], List[str]],
        _update_batch_status: Callable[..., object],
    ) -> Tuple[List[str], List[int]]:
        """
        Load PREFILLED sequences from Host KV to GPU KV if space available.
        Maintains deterministic ordering across all ranks.

        The collective allocation preflight did not move: it is the same
        single call in the same statement position, still ahead of the status
        transition, so every rank votes before any allocator mutation. The
        three worker operations this body drives (the decode DP-group stamp,
        the decode-entry selection and the status transition) arrive as
        injected collaborators; the two index lookups resolve through
        ``IndexManager`` from the context, as the sibling allocation does.
        """
        # Legacy attention modes still run on a live worker, so route their
        # boundary admission through the same collective-capacity contract as
        # mode 3.  The old local-free/pages-required loop could desynchronize
        # ranks and bypass TP replication or the decode row cap.
        # DecodeScheduler needs a TP group on every candidate, so stamp all
        # PREFILLED/ON_HOLD candidates before taking its live capacity snapshot.
        admission_candidates = (
            ctx.sched.pool.get_sequences_by_status(SequenceStatus.PREFILLED)
            + ctx.sched.pool.get_sequences_by_status(SequenceStatus.ON_HOLD)
        )
        _assign_decode_dp_groups(admission_candidates)
        new_uuids = [
            uuid for uuid in _prepare_decode_batch()
            if uuid not in set(current_decode_uuids)
        ]

        if not new_uuids:
            return current_decode_uuids, current_local_indices

        # Get local indices for sequences belonging to THIS rank
        new_local_indices = IndexManager.get_local_indices_for_uuids(
            IndexLookupRequest(
                rank=ctx.facts.rank,
                local_to_uuid=ctx.sched.seq_table.local_to_uuid,
                uuid_to_local=ctx.sched.seq_table.uuid_to_local,
                global_batch=ctx.sched.pool,
            ),
            new_uuids,
        )

        # M2b: assign the decode DP-group before the transition (no-op for G==1).
        _assign_decode_dp_groups(new_uuids)

        # Every rank participates, including ranks with no local rows, before any
        # allocator mutation.  A failed preflight is global and leaves statuses
        # untouched, so the next caller can retry safely.
        alloc_ok = self._allocate_gpu_kv_for_decode(
            ctx,
            new_local_indices,
            load_from_host=True,
            collective_preflight=True,
        )
        if not alloc_ok:
            raise RuntimeError(
                f"Rank {ctx.facts.rank}: collective GPU KV load preflight failed for "
                f"{len(new_uuids)} legacy-mode sequences"
            )

        # Mid-decode legacy loads admit PREFILLED rows whose GPU KDA slots were
        # freed at prefill end; restore them before entering IN_DECODE.
        trajectories = getattr(ctx.sched, "trajectories", None)
        kda_store = getattr(trajectories, "kda_record_store", None)
        if kda_store is not None:
            from batchgen.worker import kda_lifecycle
            group_size, group_rank, _ = trajectories.group_geometry(
                decode_attn_tp_size=ctx.facts.attn_tp_size,
                rank=ctx.facts.rank,
            )
            restored_sids = (
                kda_lifecycle.restore_decode_states(
                    kda_store,
                    [
                        int(ctx.sched.pool.get_sequence(ctx.sched.seq_table.local_to_uuid[idx]).global_idx)
                        for idx in new_local_indices
                    ],
                    group_size=group_size,
                    group_rank=group_rank,
                    rank=ctx.facts.rank,
                )
                if new_local_indices
                else ()
            )
            if hasattr(kda_lifecycle, "release_restored_decode_records"):
                kda_lifecycle.release_restored_decode_records(
                    kda_store,
                    restored_sids,
                    group_size=group_size,
                    world_size=getattr(ctx.facts, "world_size", 1),
                    rank=ctx.facts.rank,
                    sequences=[
                        ctx.sched.pool.get_sequence(uuid)
                        for uuid in new_uuids
                    ],
                )

        # Update status AFTER load completes
        _update_batch_status(
            new_uuids, SequenceStatus.IN_DECODE, StatusEdge.DECODE_ENTRY
        )

        # Build updated lists
        updated_uuids = current_decode_uuids + new_uuids
        updated_batch = current_local_indices + new_local_indices

        # Final page table rebuild with ALL active sequences
        if ctx.gpu_kv is not None and updated_batch:
            all_global_ids = IndexManager.local_indices_to_global_seq_ids(
                IndexLookupRequest(
                    rank=ctx.facts.rank,
                    local_to_uuid=ctx.sched.seq_table.local_to_uuid,
                    uuid_to_local=ctx.sched.seq_table.uuid_to_local,
                    global_batch=ctx.sched.pool,
                ),
                updated_batch,
            )
            ctx.gpu_kv.rebuild_page_table(all_global_ids)

        logging.info(
            f"Rank {ctx.facts.rank}: Loaded {len(new_uuids)} new sequences, "
            f"total decode batch now {len(updated_uuids)}"
        )

        return updated_uuids, updated_batch

    def _finalize_async_load_minimal(
        self, ctx,
        async_task: object,
        pending_uuids: List[str],
        pending_local_indices: List[int],
        pending_global_ids: List[int],
        current_decode_uuids: List[str],
        current_batch: List[int],
        gpu_manager: GPUPagedKVCacheManager,
        query_book,
        on_async_load_complete: Callable[[], None],
    ) -> Tuple[List[str], List[int]]:
        """Minimal finalize without extra rebuilds - rebuild done once at end."""

        import batchgen.kv_cache.dual_host_kv_coordinator as _dhkv
        from batchgen.kv_cache.dual_kv_cache_coordinator import (
            DualKVCacheCoordinator,
        )

        if pending_local_indices and isinstance(gpu_manager, DualKVCacheCoordinator):
            _noop_cls = getattr(_dhkv, "NoOpAsyncKVTask", None)
            _valid_tasks = (
                (_dhkv.DualAsyncKVTask, _noop_cls)
                if _noop_cls is not None
                else (_dhkv.DualAsyncKVTask,)
            )
            if not isinstance(async_task, _valid_tasks):
                raise RuntimeError(
                    "DSA async load finalize requires a completed DualAsyncKVTask"
                )

        pending_local_uuid_set = {
            ctx.sched.seq_table.local_to_uuid[idx]
            for idx in pending_local_indices
            if idx in ctx.sched.seq_table.local_to_uuid
        }

        # VALIDATION: Verify all pending_uuids exist and every local rank that
        # must hold a replica confirmed its load.  Under TP decode, the old
        # assigned-rank-only check admitted a UUID after only one of the G ranks
        # had GPU pages, causing the other ranks to enter decode with zero pages.
        group_size = ctx.facts.attn_tp_size
        valid_pending_uuids = []
        invalid_pending = []
        for uuid in pending_uuids:
            seq = ctx.sched.pool.get_sequence(uuid)
            if seq is None:
                invalid_pending.append(f"{uuid[:8]} missing from global_batch")
                continue
            if seq.assigned_rank is None:
                invalid_pending.append(f"{uuid[:8]} gid={seq.global_idx} has no assigned_rank")
                continue
            if group_size > 1:
                from batchgen.distributed.decode_dp_group import (
                    rank_in_decode_group,
                )
                must_confirm_local = rank_in_decode_group(
                    seq.decode_dp_group, ctx.facts.rank, group_size
                )
            else:
                must_confirm_local = seq.assigned_rank == ctx.facts.rank
            if must_confirm_local and uuid not in pending_local_uuid_set:
                invalid_pending.append(
                    f"{uuid[:8]} gid={seq.global_idx} rank {ctx.facts.rank} "
                    "did not confirm local load"
                )
                continue
            valid_pending_uuids.append(uuid)

        if invalid_pending:
            raise RuntimeError(
                f"Rank {ctx.facts.rank}: invalid async-load pending UUIDs; "
                f"pending_count={len(pending_uuids)}, invalid={invalid_pending[:10]}"
            )

        # Mid-decode async loads admit PREFILLED rows whose GPU KDA slots were
        # freed at prefill end; finish any pipelined async KDA restore and run
        # synchronous restore for any remaining uncovered sequences.
        trajectories = getattr(ctx.sched, "trajectories", None)
        kda_store = getattr(trajectories, "kda_record_store", None)
        if kda_store is not None:
            from batchgen.worker import kda_lifecycle
            kda_group_size, kda_group_rank, _ = trajectories.group_geometry(
                decode_attn_tp_size=ctx.facts.attn_tp_size,
                rank=ctx.facts.rank,
            )
            restored_sids: list[int] = []
            done_event = None
            if pending_local_indices:
                pending_sids = [
                    int(ctx.sched.pool.get_sequence(ctx.sched.seq_table.local_to_uuid[idx]).global_idx)
                    for idx in pending_local_indices
                ]
                registry = globals().get("_PENDING_KDA_RESTORE_BY_STORE")
                pending_handle = (
                    registry.pop(id(kda_store), None)
                    if registry is not None
                    else None
                )
                if pending_handle is not None and hasattr(
                    kda_lifecycle, "finish_restore_decode_states"
                ):
                    kda_lifecycle.finish_restore_decode_states(ctx, pending_handle)
                    done_event = getattr(pending_handle, "done_event", None)
                    covered = {
                        int(sid)
                        for sid in getattr(pending_handle, "sequence_ids", ())
                    }
                    restored_sids.extend(
                        int(sid)
                        for sid in getattr(pending_handle, "sequence_ids", ())
                    )
                    remaining_sids = [
                        sid for sid in pending_sids if sid not in covered
                    ]
                    if remaining_sids:
                        extra = kda_lifecycle.restore_decode_states(
                            kda_store,
                            remaining_sids,
                            group_size=kda_group_size,
                            group_rank=kda_group_rank,
                            rank=ctx.facts.rank,
                        )
                        restored_sids.extend(extra)
                        if extra:
                            done_event = getattr(
                                kda_store, "last_restore_done_event", done_event
                            )
                else:
                    extra = kda_lifecycle.restore_decode_states(
                        kda_store,
                        pending_sids,
                        group_size=kda_group_size,
                        group_rank=kda_group_rank,
                        rank=ctx.facts.rank,
                    )
                    restored_sids.extend(extra)
                    if extra:
                        done_event = getattr(
                            kda_store, "last_restore_done_event", None
                        )
            if hasattr(kda_lifecycle, "release_restored_decode_records"):
                kda_lifecycle.release_restored_decode_records(
                    kda_store,
                    restored_sids,
                    group_size=kda_group_size,
                    world_size=getattr(ctx.facts, "world_size", 1),
                    rank=ctx.facts.rank,
                    done_event=done_event,
                    sequences=[
                        ctx.sched.pool.get_sequence(uuid)
                        for uuid in valid_pending_uuids
                    ],
                )

        update_batch_status(
            ctx.sched.pool,
            ctx.facts.rank,
            valid_pending_uuids,
            SequenceStatus.IN_DECODE,
            StatusEdge.DECODE_ENTRY,
        )

        debug_enabled = logging.getLogger().isEnabledFor(logging.DEBUG)
        for local_idx in pending_local_indices:
            uuid = ctx.sched.seq_table.local_to_uuid[local_idx]
            seq = ctx.sched.pool.get_sequence(uuid)
            seq.grant_gpu_pages(
                seq.get_gpu_pages_for_initial_load(
                    max_step_tokens=ctx.facts.max_step_tokens,
                    crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
                ) + seq.gpu_lookahead_pages, initial=True
            )
            ctx.gpu_resident.mark_resident(uuid)
            seq.validate_metadata(f"rank {ctx.facts.rank} _finalize_async_load_minimal")
            seq.log_event(SeqEvent.KV_LOAD_DONE, ctx.facts.rank,
                f"gpu_pages={seq.gpu_pages_allocated}")
            if debug_enabled:
                logging.debug(
                    f"[LOAD_CONFIRM] Rank {ctx.facts.rank}: finalized uuid={uuid[:8]} "
                    f"gid={seq.global_idx} status=IN_DECODE gpu_pages={seq.gpu_pages_allocated} "
                    f"ctx={seq.current_context_length} host_pages={seq.host_pages_allocated}"
                )
            # Refresh query_book entry for resumed ON_HOLD sequences to prevent stale references
            if local_idx in query_book:
                refresh_query_book_entry(
                    uuid, seq,
                    query_book=query_book,
                    local_of=ctx.sched.seq_table.local_of,
                )

        on_async_load_complete()

        updated_uuids = current_decode_uuids + valid_pending_uuids
        updated_uuids.sort(key=lambda u: ctx.sched.pool.get_sequence(u).global_idx)
    
        uuid_to_local = {}
        for idx in current_batch:
            uuid = ctx.sched.seq_table.local_to_uuid.get(idx)
            if uuid:
                uuid_to_local[uuid] = idx
        for idx in pending_local_indices:
            uuid = ctx.sched.seq_table.local_to_uuid.get(idx)
            if uuid:
                uuid_to_local[uuid] = idx
    
        updated_batch = [uuid_to_local[u] for u in updated_uuids if u in uuid_to_local]

        if ctx.lifecycle_observer is not None and pending_local_indices:
            ctx.lifecycle_observer.on_sequences_resumed(
                [ctx.sched.pool.get_sequence(ctx.sched.seq_table.local_to_uuid[i]).global_idx
                 for i in pending_local_indices]
            )
        return updated_uuids, updated_batch

    def rebuild_page_table_for_batch(
        self,
        batch: List[int],
        gpu_manager: Optional[GPUPagedKVCacheManager],
        *,
        rank: int,
        global_batch: Any,
        phase_state: Any,
        attn_wrapper: Any,
        seq_table: Optional[Any] = None,
    ) -> None:
        """Consolidated page table rebuild - single place to rebuild."""
        if gpu_manager is None or not gpu_manager.is_initialized:
            phase_state.bind_step(attn_wrapper, cur_batch=[])
            return

        if not batch:
            # Clear the page table to empty state when batch is empty
            phase_state.bind_step(attn_wrapper, cur_batch=[])
            gpu_manager.clear_page_table()
            return

        table = seq_table if seq_table is not None else self._seq_table
        if table is None:
            raise RuntimeError("SequenceTable is required for rebuild_page_table_for_batch")
        global_ids = IndexManager.local_indices_to_global_seq_ids(
            IndexLookupRequest(
                rank=rank,
                local_to_uuid=table.local_to_uuid,
                uuid_to_local=table.uuid_to_local,
                global_batch=global_batch,
            ),
            batch,
        )
        # Filter out sequences not registered in the GPU manager.
        # During decode->prefill->decode transitions with mid-decode admission,
        # the batch can contain sequences whose GPU KV allocation failed or was
        # not yet registered. Passing such IDs to rebuild_page_table crashes
        # with KeyError. Filter them here and log.
        manager_sequences = getattr(gpu_manager, "_sequences", None)
        if manager_sequences is not None:
            allocated_ids = [gid for gid in global_ids if gid in manager_sequences]
            if len(allocated_ids) < len(global_ids):
                missing = [gid for gid in global_ids if gid not in manager_sequences]
                logging.error(
                    f"Rank {rank}: rebuild_page_table_for_batch: filtering "
                    f"{len(missing)} unallocated sequences out of {len(global_ids)}: "
                    f"first_missing={missing[:10]}"
                )
                global_ids = allocated_ids
        if not global_ids:
            phase_state.bind_step(attn_wrapper, cur_batch=[])
            gpu_manager.clear_page_table()
            return
        gpu_manager.rebuild_page_table(global_ids)
        phase_state.bind_step(attn_wrapper, cur_batch=global_ids)
