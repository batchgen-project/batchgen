"""CPU unit tests for model-layer KV coordinators moved out of batchgen/kv_cache/ (L5)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from batchgen.models.deepseek.deepseekv4_flash.kv_coordinator import (
    DeepSeekV4GPUKVCoordinator,
    DeepSeekV4HostKVCoordinator,
)

ROOT = Path(__file__).resolve().parents[2]
KV_CACHE_DIR = ROOT / "batchgen" / "kv_cache"


def test_kv_cache_directory_has_no_model_named_coordinator_modules() -> None:
    files = {p.name for p in KV_CACHE_DIR.glob("*.py")}
    assert "kimi_linear_kv_coordinator.py" not in files
    assert "deepseek_v4_kv_coordinator.py" not in files


def test_deepseek_v4_coordinators_preserve_init_and_reverse_teardown_order() -> None:
    events: list[tuple[str, str]] = []

    class _FakeHostComp:
        def __init__(self, name: str, is_state: bool = False) -> None:
            self.name = name
            self.is_state = is_state

        def initialize(self, *args, **kwargs):
            events.append(("init", self.name))
            return self.name

        def shutdown(self):
            events.append(("shutdown", self.name))
            return self.name

    host = DeepSeekV4HostKVCoordinator(
        swa=_FakeHostComp("swa"),
        compressor_c4=_FakeHostComp("compressor_c4"),
        compressor_c4_state=_FakeHostComp("compressor_c4_state", is_state=True),
        indexer_c4_state=_FakeHostComp("indexer_c4_state", is_state=True),
    )
    host.initialize(device_index=0, create_region=True)
    host.shutdown()
    assert events == [
        ("init", "swa"),
        ("init", "compressor_c4"),
        ("init", "compressor_c4_state"),
        ("init", "indexer_c4_state"),
        ("shutdown", "indexer_c4_state"),
        ("shutdown", "compressor_c4_state"),
        ("shutdown", "compressor_c4"),
        ("shutdown", "swa"),
    ]

    gpu_events: list[tuple[str, str]] = []

    class _FakeGpuComp:
        def __init__(self, name: str) -> None:
            self.name = name

        def initialize(self):
            gpu_events.append(("init", self.name))
            return self.name

        def destroy(self, *, empty_cuda_cache: bool = False):
            gpu_events.append(("destroy", self.name))
            return empty_cuda_cache

    gpu = DeepSeekV4GPUKVCoordinator(
        swa=_FakeGpuComp("swa"),
        compressor_c128=_FakeGpuComp("compressor_c128"),
        compressor_c128_state=_FakeGpuComp("compressor_c128_state"),
    )
    gpu.initialize()
    gpu.destroy(empty_cuda_cache=True)
    assert gpu_events == [
        ("init", "swa"),
        ("init", "compressor_c128"),
        ("init", "compressor_c128_state"),
        ("destroy", "compressor_c128_state"),
        ("destroy", "compressor_c128"),
        ("destroy", "swa"),
    ]


def test_kimi_linear_layer_maps_are_complementary(monkeypatch) -> None:
    gpu_mod = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
    gpu_mod.GPUPagedKVCacheManager = object
    gpu_mod.GPUPagedKVConfig = SimpleNamespace
    monkeypatch.setitem(sys.modules, "batchgen.kv_cache.gpu_paged_kv_manager", gpu_mod)

    path = ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "kv_coordinator.py"
    spec = importlib.util.spec_from_file_location("_test_kimi_kv_coord", path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_test_kimi_kv_coord", mod)
    spec.loader.exec_module(mod)

    cfg = SimpleNamespace(
        num_hidden_layers=8,
        is_kda_layer=lambda idx: idx in (0, 1, 2, 4, 5, 6),
    )
    mla_map, kda_map, layer_is_kda, num_mla, num_kda = mod.build_kimi_linear_layer_maps(cfg)
    assert (num_mla, num_kda) == (2, 6)
    assert mla_map == [-1, -1, -1, 0, -1, -1, -1, 1]
    assert kda_map == [0, 1, 2, -1, 3, 4, 5, -1]
    assert layer_is_kda == [True, True, True, False, True, True, True, False]
