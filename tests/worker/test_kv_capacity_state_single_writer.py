"""Unit and single-writer contract tests for KVCapacityState."""

from __future__ import annotations

from batchgen.worker.kv_capacity_state import KVCapacityState, MODULE_CONTRACT
from batchgen.worker.gpu_residency import GpuResidencySet


def test_kv_capacity_state_initialization_and_mutators():
    residency = GpuResidencySet()
    state = KVCapacityState(gpu_residency_set=residency)
    assert state.sequences_with_gpu_kv is residency
    assert state.gpu_kv_cache_size_gb == 0.0
    assert not state.gpu_kv_pool_created

    state.update_gpu_pool_state(cache_size_gb=12.5, pool_created=True)
    assert state.gpu_kv_cache_size_gb == 12.5
    assert state.gpu_kv_pool_created

    state.update_host_kv_views(host_kv_cache_size=1024, page_tokens=32)
    assert state.host_kv_cache_size == 1024
    assert state.host_kv_page_tokens == 32

    assert state.record_watermark_check() == 1
    assert state.record_watermark_check() == 2

    state.set_migration_skip_tp(True)
    assert state.logged_migration_skip_tp

    state.verify_deployment_length(True)
    assert state.deployment_length_verified


def test_kv_capacity_state_module_contract():
    assert MODULE_CONTRACT["state_lifetime"] == "process"
    assert "KVCapacityState.gpu_paged_kv_cache_manager" in MODULE_CONTRACT["owned_mutable_state"]
    assert "batchgen.worker.gpu_residency" in MODULE_CONTRACT["allowed_collaborators"]
