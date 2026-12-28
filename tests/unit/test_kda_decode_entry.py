"""CPU reproduction of reclaimable device memory blocking decode KV remap."""

from types import SimpleNamespace

import batchgen.worker.kv_capacity_engine as kv_cap_mod
from batchgen.worker.kv_capacity_state import KVCapacityState


def test_decode_remap_reclaims_prefill_allocator_reserve(monkeypatch):
    device = "cuda:0"
    driver_free = 3
    reclaimable_reserve = 2
    pool_chunks = 4
    synchronized = False
    mapped = False

    def synchronize(target):
        nonlocal synchronized
        assert target == device
        synchronized = True

    def empty_cache():
        nonlocal driver_free
        assert synchronized, "prefill stream work must retire before cache release"
        driver_free += reclaimable_reserve

    def remap():
        nonlocal mapped
        if driver_free < pool_chunks:
            raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY: cached blocks withheld from VMM")
        mapped = True

    monkeypatch.setattr(kv_cap_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kv_cap_mod.torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(kv_cap_mod.torch.cuda, "empty_cache", empty_cache)

    pool = SimpleNamespace(
        device=device, uses_fixed_address_pool=True, pool_is_mapped=False,
        initialize=remap, get_stats=lambda: SimpleNamespace(num_total_pages=pool_chunks),
    )
    kv_state = KVCapacityState()
    kv_state.gpu_paged_kv_cache_manager = pool
    kv_state.gpu_kv_pool_created = True
    engine = kv_cap_mod.KVCapacityEngine(kv_state)
    engine._remap_reused_kv_pool(rank=0)

    assert mapped
