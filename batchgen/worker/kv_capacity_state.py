"""Responsibility: Track GPU and host KV capacity for one rank.
Owns: Pool bindings, watermarks, migration counters and deferred append bundles.
Depends on: GPU residency records.
Out of scope: Admission decisions and execution of transfers.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own the rank-local GPU and host KV capacity state, sizing parameters, "
        "deferred KV append channel bundles, and migration/watermark counters."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "KVCapacityState.gpu_paged_kv_cache_manager",
        "KVCapacityState.gpu_kv_cache_size_gb",
        "KVCapacityState.gpu_kv_cached_pool_gb",
        "KVCapacityState.gpu_kv_pool_created",
        "KVCapacityState.gpu_kv_sizing_provisional",
        "KVCapacityState.sequences_with_gpu_kv",
        "KVCapacityState.host_paged_kv_worker_view",
        "KVCapacityState.host_paged_kv_worker_view_aux",
        "KVCapacityState.host_kv_cache_size",
        "KVCapacityState.global_host_kv_cache_size_gb",
        "KVCapacityState.host_kv_page_bytes_all_layers",
        "KVCapacityState.host_kv_page_tokens",
        "KVCapacityState.host_kv_page_stats",
        "KVCapacityState.aux_layers_with_slots_cache",
        "KVCapacityState.num_k_storage_tokens",
        "KVCapacityState.token_k_cache_byte_size",
        "KVCapacityState.adaptive_chunk_sizer",
        "KVCapacityState.deferred_kv_batch",
        "KVCapacityState.deferred_kv_entries",
        "KVCapacityState.deferred_kv_entries_aux",
        "KVCapacityState.deferred_kv_worker_view",
        "KVCapacityState.deferred_kv_worker_view_aux",
        "KVCapacityState.watermark_check_counter",
        "KVCapacityState.watermark_deferral_free_pages",
        "KVCapacityState.logged_migration_skip_tp",
        "KVCapacityState.migrated_sequences",
        "KVCapacityState.pending_migrated_query_book",
        "KVCapacityState.deployment_length_verified",
    ),
    "allowed_collaborators": (
        "batchgen.worker.gpu_residency",
    ),
}

from typing import Any, Dict, Iterable, List, Optional, Set

from batchgen.worker.gpu_residency import GpuResidencySet

_UNSET: Any = object()


class KVCapacityState:
    """Single authority for GPU/host KV capacity state and deferred append buffers."""

    __slots__ = (
        "gpu_paged_kv_cache_manager",
        "gpu_kv_cache_size_gb",
        "gpu_kv_cached_pool_gb",
        "gpu_kv_pool_created",
        "gpu_kv_sizing_provisional",
        "sequences_with_gpu_kv",
        "host_paged_kv_worker_view",
        "host_paged_kv_worker_view_aux",
        "host_kv_cache_size",
        "global_host_kv_cache_size_gb",
        "host_kv_page_bytes_all_layers",
        "host_kv_page_tokens",
        "host_kv_page_stats",
        "aux_layers_with_slots_cache",
        "num_k_storage_tokens",
        "token_k_cache_byte_size",
        "adaptive_chunk_sizer",
        "deferred_kv_batch",
        "deferred_kv_entries",
        "deferred_kv_entries_aux",
        "deferred_kv_worker_view",
        "deferred_kv_worker_view_aux",
        "watermark_check_counter",
        "watermark_deferral_free_pages",
        "logged_migration_skip_tp",
        "migrated_sequences",
        "pending_migrated_query_book",
        "deployment_length_verified",
    )

    def __init__(self, *, gpu_residency_set: Optional[Any] = None) -> None:
        self.gpu_paged_kv_cache_manager: Optional[Any] = None
        self.gpu_kv_cache_size_gb: Optional[float] = None
        self.gpu_kv_cached_pool_gb: Optional[float] = None
        self.gpu_kv_pool_created: bool = False
        self.gpu_kv_sizing_provisional: bool = False
        self.sequences_with_gpu_kv: Any = (
            gpu_residency_set if gpu_residency_set is not None else GpuResidencySet()
        )

        self.host_paged_kv_worker_view: Optional[Any] = None
        self.host_paged_kv_worker_view_aux: Optional[Any] = None
        self.host_kv_cache_size: int = 0
        self.global_host_kv_cache_size_gb: float = 0.0
        self.host_kv_page_bytes_all_layers: int = 0
        self.host_kv_page_tokens: int = 16
        self.host_kv_page_stats: Dict[str, Any] = {}
        self.aux_layers_with_slots_cache: Any = False
        self.num_k_storage_tokens: int = 0
        self.token_k_cache_byte_size: int = 0
        self.adaptive_chunk_sizer: Optional[Any] = None

        self.deferred_kv_batch: Optional[Any] = None
        self.deferred_kv_entries: List[Any] = []
        self.deferred_kv_entries_aux: List[Any] = []
        self.deferred_kv_worker_view: Optional[Any] = None
        self.deferred_kv_worker_view_aux: Optional[Any] = None

        self.watermark_check_counter: Optional[int] = None
        self.watermark_deferral_free_pages: Optional[int] = None
        self.logged_migration_skip_tp: bool = False
        self.migrated_sequences: Set[Any] = set()
        self.pending_migrated_query_book: Dict[Any, Any] = {}
        self.deployment_length_verified: bool = False

    def update_gpu_pool_state(
        self,
        *,
        manager: Any = _UNSET,
        cache_size_gb: Any = _UNSET,
        cached_pool_gb: Any = _UNSET,
        pool_created: Optional[bool] = None,
        sizing_provisional: Optional[bool] = None,
    ) -> None:
        if manager is not _UNSET:
            self.gpu_paged_kv_cache_manager = manager
        if cache_size_gb is not _UNSET:
            self.gpu_kv_cache_size_gb = (
                None if cache_size_gb is None else float(cache_size_gb)
            )
        if cached_pool_gb is not _UNSET:
            self.gpu_kv_cached_pool_gb = (
                None if cached_pool_gb is None else float(cached_pool_gb)
            )
        if pool_created is not None:
            self.gpu_kv_pool_created = bool(pool_created)
        if sizing_provisional is not None:
            self.gpu_kv_sizing_provisional = bool(sizing_provisional)

    def update_host_kv_views(
        self,
        *,
        worker_view: Any = _UNSET,
        worker_view_aux: Any = _UNSET,
        host_kv_cache_size: Optional[int] = None,
        global_host_kv_cache_size_gb: Optional[float] = None,
        page_bytes: Optional[int] = None,
        page_tokens: Optional[int] = None,
        page_stats: Optional[Dict[str, Any]] = None,
        aux_layers_cache: Any = _UNSET,
        num_k_storage_tokens: Optional[int] = None,
        token_k_cache_byte_size: Optional[int] = None,
        adaptive_chunk_sizer: Any = _UNSET,
    ) -> None:
        if worker_view is not _UNSET:
            self.host_paged_kv_worker_view = worker_view
        if worker_view_aux is not _UNSET:
            self.host_paged_kv_worker_view_aux = worker_view_aux
        if host_kv_cache_size is not None:
            self.host_kv_cache_size = int(host_kv_cache_size)
        if global_host_kv_cache_size_gb is not None:
            self.global_host_kv_cache_size_gb = float(global_host_kv_cache_size_gb)
        if page_bytes is not None:
            self.host_kv_page_bytes_all_layers = int(page_bytes)
        if page_tokens is not None:
            self.host_kv_page_tokens = int(page_tokens)
        if page_stats is not None:
            self.host_kv_page_stats = dict(page_stats)
        if aux_layers_cache is not _UNSET:
            self.aux_layers_with_slots_cache = aux_layers_cache
        if num_k_storage_tokens is not None:
            self.num_k_storage_tokens = int(num_k_storage_tokens)
        if token_k_cache_byte_size is not None:
            self.token_k_cache_byte_size = int(token_k_cache_byte_size)
        if adaptive_chunk_sizer is not _UNSET:
            self.adaptive_chunk_sizer = adaptive_chunk_sizer

    def set_aux_layers_with_slots_cache(self, value: Any) -> None:
        self.aux_layers_with_slots_cache = value

    def set_host_kv_page_stats(self, page_stats: Dict[str, Any]) -> None:
        self.host_kv_page_stats = dict(page_stats)

    def update_deferred_kv_channel(
        self,
        *,
        batch: Any = _UNSET,
        entries: Any = _UNSET,
        entries_aux: Any = _UNSET,
        worker_view: Any = _UNSET,
        worker_view_aux: Any = _UNSET,
    ) -> None:
        if batch is not _UNSET:
            self.deferred_kv_batch = batch
        if entries is not _UNSET:
            self.deferred_kv_entries = entries
        if entries_aux is not _UNSET:
            self.deferred_kv_entries_aux = entries_aux
        if worker_view is not _UNSET:
            self.deferred_kv_worker_view = worker_view
        if worker_view_aux is not _UNSET:
            self.deferred_kv_worker_view_aux = worker_view_aux

    def clear_deferred_kv_channel(self, reset_views: bool = True) -> None:
        self.deferred_kv_entries = []
        self.deferred_kv_entries_aux = []
        if reset_views:
            self.deferred_kv_batch = None
            self.deferred_kv_worker_view = None
            self.deferred_kv_worker_view_aux = None

    def record_watermark_check(self) -> int:
        if self.watermark_check_counter is None:
            self.watermark_check_counter = 0
        self.watermark_check_counter += 1
        return self.watermark_check_counter

    def set_watermark_deferral_free_pages(
        self, total_free_pages: Optional[int]
    ) -> None:
        self.watermark_deferral_free_pages = (
            None if total_free_pages is None else int(total_free_pages)
        )

    def set_migration_skip_tp(self, skipped: bool) -> None:
        self.logged_migration_skip_tp = bool(skipped)

    def record_migration_receive(self, uuid: Any, payload: Dict[str, Any]) -> None:
        self.migrated_sequences.add(uuid)
        self.pending_migrated_query_book[uuid] = payload

    def pop_pending_migration(self, uuid: Any) -> Optional[Dict[str, Any]]:
        return self.pending_migrated_query_book.pop(uuid, None)

    def record_migrated_sequences(
        self,
        sequences: Iterable[Any],
        query_book: Optional[Dict[Any, Any]] = None,
    ) -> None:
        self.migrated_sequences = set(sequences)
        if query_book is not None:
            self.pending_migrated_query_book = dict(query_book)

    def verify_deployment_length(self, verified: bool = True) -> None:
        self.deployment_length_verified = bool(verified)

    def drop_refs_for_shutdown(self) -> None:
        """Drop GPU/host KV handles before Weights_Storage unmaps."""
        self.gpu_paged_kv_cache_manager = None
        self.host_paged_kv_worker_view = None
        self.host_paged_kv_worker_view_aux = None
        self.deferred_kv_batch = None
        self.deferred_kv_entries.clear()
        self.deferred_kv_entries_aux.clear()
        self.deferred_kv_worker_view = None
        self.deferred_kv_worker_view_aux = None
        self.adaptive_chunk_sizer = None
        self.pending_migrated_query_book = None
