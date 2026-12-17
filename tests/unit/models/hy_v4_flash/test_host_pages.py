"""Check HY4 Flash primary and auxiliary host capacity at the page boundary."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from batchgen.contracts.kv_profile import override_kv_catalog_for_test
from batchgen.kv_cache import host_kv_mananger_config as builder
from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as init
from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
from batchgen.models.kv_profiles import DEFAULT_KV_CATALOG
from .test_eager import release as _release_fixture

release = _release_fixture


class HostView:
    """Contiguous, K-only native layout with checked page bounds."""

    def __init__(self, config):
        self.config = config
        self.page_bytes = config.page_size_tokens * config.k_head_dim * config.k_element_size_bytes

    def get_stats(self):
        return SimpleNamespace(num_total_pages=self.config.num_pages)

    def k_page_ptr(self, layer, page):
        assert 0 <= layer < self.config.num_layers and 0 <= page < self.config.num_pages
        return (layer * self.config.num_pages + page) * self.page_bytes


@pytest.mark.parametrize("model_name", ["tencent/Hy4-flash", "tencent/Hy4-flash-FP8"])
@pytest.mark.parametrize("kv_dtype,width,dtype", [
    ("bfloat16", 576, torch.bfloat16), ("bf16", 576, torch.bfloat16),
    ("fp8_ds_mla", 512 + 4 * 4 + 64 * 2, torch.uint8),
])
def test_host_page_budget_and_aux_state(release, monkeypatch, model_name, kv_dtype, width, dtype):
    config = replace(release, quantization="fp8" if model_name.endswith("-FP8") else "bf16")
    monkeypatch.setattr(init, "load_serving_config", lambda _: config)
    monkeypatch.setattr(builder, "bg_lib", SimpleNamespace(HostPagedKVConfig=SimpleNamespace))
    args = SimpleNamespace(gpu_arch="sm120", world_size=1, cache_dir=None, kv_dtype=kv_dtype)
    engine = init.HyV4FlashInitializer(args).engine_config
    assert engine.Basic_Config.kv_dtype_torch == dtype
    for pool in (engine.Host_Paged_KV_Config, engine.Device_Paged_KV_Config):
        assert (pool.num_layers, pool.page_size, pool.num_k_heads, pool.k_head_dim) == (42, 64, 1, width)
        assert pool.kv_dtype == str(dtype).removeprefix("torch.")

    page_bytes = 42 * 64 * width * dtype.itemsize
    profile = DEFAULT_KV_CATALOG.resolve_primary(model_name, kv_dtype=kv_dtype)
    assert profile.num_layers * profile.bytes_per_page() == page_bytes
    physical = init.cache_bytes(config, kv_pages=1, page_tokens=64, index_pages=0, slots=0, kv_dtype=kv_dtype)
    assert physical.latent_kv == page_bytes
    phase = SimpleNamespace(model=torch.nn.Identity(), config=config, device=torch.device("cpu"))
    with override_kv_catalog_for_test(DEFAULT_KV_CATALOG):
        gpu = builder.build_gpu_kv_config(model_name, [64], kv_dtype=kv_dtype)
        assert (gpu.k_head_dim, gpu.kv_dtype) == (width, dtype)
        with pytest.raises(ValueError, match="one page"):
            builder.build_host_kv_config(model_name, page_bytes - 1, kv_dtype=kv_dtype)
        for budget, pages in ((page_bytes, 1), (2 * page_bytes - 1, 1), (2 * page_bytes, 2)):
            native = builder.build_host_kv_config(model_name, budget, kv_dtype=kv_dtype)
            assert native.num_pages == pages
            view = HostView(native)
            owner = SimpleNamespace(
                engine_config=engine, core_engine=SimpleNamespace(host_paged_kv_worker_view=view),
                rank=0, world_size=1, host_pages=None,
            )
            worker = FlashWorkerModel(owner, phase)
            assert (worker.kv_width, worker.kv_dtype) == (width, dtype)
            _, arena = worker._host()
            assert worker._host()[1] is arena
            assert arena.page_tokens == 64 and len(arena.layers) == 12
            # One side record per primary page, outside the primary byte budget.
            assert arena.record_bytes == 24 + 12 * (16 * 132 + 4 * 131 * 4) == 50_520
            assert arena.data.numel() == pages * 50_520

            owner.host_pages = None
            view.page_bytes *= 2
            with pytest.raises(ValueError, match="host MLA layer stride"):
                worker._host()
            assert owner.host_pages is None


def test_host_pages_refuse_unknown_kv_format(release, monkeypatch):
    monkeypatch.setattr(init, "load_serving_config", lambda _: release)
    args = SimpleNamespace(gpu_arch="hopper", world_size=1, cache_dir=None, kv_dtype="unknown")
    with pytest.raises(ValueError, match="kv_dtype.*unknown"):
        init.HyV4FlashInitializer(args)
    with pytest.raises(ValueError, match="kv_dtype.*unknown"):
        init.cache_bytes(release, kv_pages=1, page_tokens=64, index_pages=0, slots=0, kv_dtype="unknown")
    with pytest.raises(ValueError, match="unknown"):
        DEFAULT_KV_CATALOG.resolve_primary("tencent/Hy4-flash", kv_dtype="unknown")
    manager = SimpleNamespace(engine_config=SimpleNamespace(Basic_Config=args))
    phase = SimpleNamespace(model=torch.nn.Identity(), config=release, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="kv_dtype.*unknown"):
        FlashWorkerModel(manager, phase)
