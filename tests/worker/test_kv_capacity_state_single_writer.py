"""Unit and single-writer contract tests for KVCapacityState."""

from __future__ import annotations

from batchgen.worker.kv_capacity_state import KVCapacityState, MODULE_CONTRACT
from batchgen.worker.gpu_residency import GpuResidencySet


def test_kv_capacity_state_initialization_and_mutators():
    residency = GpuResidencySet()
    state = KVCapacityState(gpu_residency_set=residency)
    assert state.sequences_with_gpu_kv is residency
    assert state.gpu_kv_cache_size_gb is None
    assert state.gpu_kv_cached_pool_gb is None
    assert not state.gpu_kv_pool_created
    assert not state.gpu_kv_sizing_provisional
    assert state.aux_layers_with_slots_cache is False
    assert state.watermark_check_counter is None
    assert state.deferred_kv_entries == []
    assert state.deferred_kv_entries_aux == []
    assert state.migrated_sequences == set()
    assert state.pending_migrated_query_book == {}

    state.update_gpu_pool_state(cache_size_gb=12.5, cached_pool_gb=12.5, pool_created=True)
    assert state.gpu_kv_cache_size_gb == 12.5
    assert state.gpu_kv_cached_pool_gb == 12.5
    assert state.gpu_kv_pool_created

    state.update_host_kv_views(host_kv_cache_size=1024, page_tokens=32)
    assert state.host_kv_cache_size == 1024
    assert state.host_kv_page_tokens == 32

    state.set_aux_layers_with_slots_cache(None)
    assert state.aux_layers_with_slots_cache is None
    state.set_aux_layers_with_slots_cache(frozenset({0, 2}))
    assert state.aux_layers_with_slots_cache == frozenset({0, 2})

    assert state.record_watermark_check() == 1
    assert state.record_watermark_check() == 2

    state.set_migration_skip_tp(True)
    assert state.logged_migration_skip_tp

    state.record_migration_receive("seq-1", {"slot": 4})
    assert "seq-1" in state.migrated_sequences
    assert state.pop_pending_migration("seq-1") == {"slot": 4}
    assert state.pop_pending_migration("seq-1") is None

    view_p, view_a = object(), object()
    state.update_deferred_kv_channel(
        batch=([1], [2]),
        entries=[(0, "k", "v")],
        entries_aux=[(0, "ak", None, None)],
        worker_view=view_p,
        worker_view_aux=view_a,
    )
    state.clear_deferred_kv_channel(reset_views=False)
    assert state.deferred_kv_entries == []
    assert state.deferred_kv_entries_aux == []
    assert state.deferred_kv_batch == ([1], [2])
    assert state.deferred_kv_worker_view is view_p
    assert state.deferred_kv_worker_view_aux is view_a

    state.clear_deferred_kv_channel(reset_views=True)
    assert state.deferred_kv_batch is None
    assert state.deferred_kv_worker_view is None
    assert state.deferred_kv_worker_view_aux is None

    state.verify_deployment_length(True)
    assert state.deployment_length_verified


def test_kv_capacity_state_default_residency_set():
    state = KVCapacityState()
    assert isinstance(state.sequences_with_gpu_kv, GpuResidencySet)


def test_kv_capacity_state_module_contract():
    assert MODULE_CONTRACT["state_lifetime"] == "process"
    assert "KVCapacityState.gpu_paged_kv_cache_manager" in MODULE_CONTRACT["owned_mutable_state"]
    assert "batchgen.worker.gpu_residency" in MODULE_CONTRACT["allowed_collaborators"]
