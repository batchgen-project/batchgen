"""Responsibility: Define the worker interfaces for prefill, decode admission and DMA shutdown.
Owns: Structural types for capacity, collectives, metrics and transport.
Depends on: Standard library typing primitives.
Out of scope: KV allocation, scheduling decisions and engine construction.
"""

from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

MODULE_CONTRACT = {
    "purpose": "Describe worker collaborators independently of engine implementations.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


class KVAppendWaiter(Protocol):
    def _wait_pending_kv_append_tasks(
        self,
        ctx,
        *,
        sync_distributed_errors: bool = False,
        defer_errors: bool = False,
        device_sync: bool = True,
        async_dma: Any,
        cohort_shutdown_probe: Optional[Callable[[], bool]] = None,
        deadline_check: Optional[Callable[[str], None]] = None,
    ) -> Any: ...


class PrefillKVProtocol(KVAppendWaiter, Protocol):
    def _get_effective_chunk_size(self, ctx) -> int: ...
    def _get_host_kv_free_pages(self, ctx) -> int: ...
    def _get_host_kv_total_pages(self) -> int: ...
    def _host_views_by_group(self, ctx) -> dict: ...


class PrefillRankSyncProtocol(Protocol):
    def sync_prefill_moe_rank_counts(
        self,
        *,
        rank: int,
        world_size: int,
        torch_device: Any,
        parallel_manager: Any,
        local_token_count: int,
        reason: str,
        decode_attn_tp_size: int,
    ) -> int: ...


class PrefillObservabilityProtocol(Protocol):
    def _emit_prefix_cache_metric(self, ctx, phase: str, **fields) -> None: ...
    def _prefix_host_resource_fields(self, ctx) -> dict[str, int]: ...
    def _log_prefill_entry_hbm(self, ctx, when: str) -> None: ...
    def _log_phase_memory_ledger(
        self, ctx, label: str, *, decode_model, phase_mem_switch_index: int
    ) -> None: ...


class PrefillTransportProtocol(Protocol):
    @property
    def plan(self) -> Any: ...
    def stop(self) -> None: ...
    def start(self, manager, task, engine, rank, local_rank) -> None: ...
    def install_plan(
        self, manager, task, rank, world_size, local_rank, local_world_size
    ) -> None: ...
    def uninstall_replica_transport(self, *, engine: Any, rank: int) -> None: ...
    def install_replica_transport(
        self,
        *,
        rank: int,
        world_size: int,
        local_rank: int,
        local_world_size: int,
        parallel_manager: Any,
        daemon_weight_source: bool,
        weight_copy_fingerprint: str,
        engine: Any,
        num_prefill_module_buffer: Any,
        shm_prefix: str,
        exchange: Callable[[int, int], Tuple[int, int]],
    ) -> bool: ...


class KVDecodeEntryProtocol(Protocol):
    def _shared_page_identity_sources(self, ctx, manager) -> Any: ...
    def _snapshot_decode_capacity(self, ctx) -> Any: ...


class KVCapacityPlannerProtocol(Protocol):
    def _gather_host_kv_stats_by_node(
        self, ctx, worker_view: Optional[object],
        *,
        need_reclaimable: bool = True,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, int]]: ...
    def _get_effective_chunk_size(self, ctx) -> int: ...
    def _make_boundary_decision_request(
        self,
        ctx,
        decode_uuids: List[str],
        global_seq_state: Dict[str, Dict],
        global_candidate_info: Dict[str, Dict],
        per_rank_free: List[int],
        per_rank_total: List[int],
        chunk_size: int,
        per_node_host_stats: Optional[List[Dict[str, int]]],
        max_rank_bsz,
    ) -> Any: ...


class KVReleaseProtocol(Protocol):
    def _release_gpu_kv_pages(
        self, ctx, local_sequence_ids: List[int]
    ) -> None: ...
    def _release_host_kv_pages_for_batch(
        self, ctx, uuids: List[str], *, remaining_decode_uuids: List[str]
    ) -> None: ...


class KVCapacityExecutorProtocol(KVReleaseProtocol, Protocol):
    def _allocate_gpu_pages_with_host_identity(
        self,
        ctx,
        manager,
        global_sequence_ids: Sequence[int],
        sequence_tokens: Sequence[int],
    ) -> Any: ...
    def _collective_gpu_kv_allocation_preflight(
        self, ctx, required_pages: int, free_pages: int,
        *,
        invariant_error: Optional[str] = None,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> bool: ...
    def _collective_host_kv_growth_capacity_ok(
        self,
        ctx,
        host_grow_requests: List[Tuple[int, int]],
        worker_view: Optional[object] = None,
        *,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> bool: ...
    def _extend_gpu_kv_allocation(self, ctx, pages_by_uuid: Dict[str, int]) -> bool: ...
    def _host_views_by_group(self, ctx) -> dict: ...
    def _launch_dual_host_kv_load(
        self,
        ctx,
        pointers: Any,
        *,
        on_primary_launched: Optional[Callable[[object], None]] = None,
    ) -> Any: ...
    def _mirror_group_host_page_tables(
        self, ctx, uuids: List[str],
        *,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> None: ...
    def _prepare_dual_kv_load_pointers(
        self,
        ctx,
        gpu_manager: Any,
        new_global_ids: List[int],
        existing_global_ids: Optional[List[int]] = None,
    ) -> Any: ...
    def _reclaim_host_prefix_pages_for_growth(
        self,
        ctx,
        growth_entries: List[Tuple[str, int, object]],
        worker_view: Optional[object],
        *,
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> int: ...
    def _release_kda_state_slots(
        self, ctx, global_sequence_ids: List[int]
    ) -> None: ...
    def _release_prefix_cache_attachments(
        self, ctx, global_sequence_ids: Sequence[int]
    ) -> None: ...


class KVPageBoundaryProtocol(
    KVCapacityPlannerProtocol, KVCapacityExecutorProtocol, KVAppendWaiter, Protocol
):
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
        _get_host_kv_utilization: Callable[[], Dict[str, int]],
        _credit_reclaimable_prefix_pages: Callable[
            [Dict[str, int]], Dict[str, int]
        ],
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
        device: Optional[object] = None,
    ) -> bool: ...
    def _credit_reclaimable_prefix_pages(
        self, ctx, stats: Dict[str, int]
    ) -> Dict[str, int]: ...
    def _finalize_async_load_minimal(
        self,
        ctx,
        async_task: object,
        pending_uuids: List[str],
        pending_local_indices: List[int],
        pending_global_ids: List[int],
        current_decode_uuids: List[str],
        current_batch: List[int],
        gpu_manager: Any,
        query_book,
        on_async_load_complete: Callable[[], None],
    ) -> Tuple[List[str], List[int]]: ...
    def _get_host_kv_utilization(self, ctx) -> Dict[str, int]: ...
    def rebuild_page_table_for_batch(
        self,
        batch: List[int],
        gpu_manager: Any,
        *,
        rank: int,
        global_batch: Any,
        phase_state: Any,
        attn_wrapper: Any,
        seq_table: Any = None,
    ) -> None: ...


class DecodeRankSyncProtocol(Protocol):
    def _sync_decode_uuids_tensor(
        self, context, *, decode_uuids: List[str]
    ) -> List[str]: ...
    def _sync_completion_status_tensor(
        self, context, *, decode_uuids: List[str]
    ) -> Tuple[set[str], List[str]]: ...


class DecodeWaveKVProtocol(KVReleaseProtocol, Protocol):
    def _put_sequences_on_hold(
        self, ctx, uuids: List[str], *, _sync_sequence_metadata: Callable[..., None],
        deadline_check: Optional[Callable[[str], None]] = None,
        shutdown_probe: Optional[Callable[[], bool]] = None,
    ) -> None: ...
